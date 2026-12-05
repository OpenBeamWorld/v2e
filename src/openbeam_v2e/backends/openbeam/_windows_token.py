# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Owner-only token files using the Windows access control list on the open handle."""

from __future__ import annotations

import ctypes as ct
import os
import re
from ctypes.wintypes import BOOL, DWORD, HANDLE, LPCWSTR, LPVOID, LPWSTR
from functools import lru_cache
from pathlib import Path


class _SecurityAttributes(ct.Structure):
    _fields_ = [("length", DWORD), ("descriptor", LPVOID), ("inherit_handle", BOOL)]


@lru_cache(maxsize=1)
def _libraries():
    api = ct.WinDLL("advapi32", use_last_error=True)
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    api.GetTokenInformation.argtypes = [HANDLE, ct.c_int, LPVOID, DWORD, ct.POINTER(DWORD)]
    api.ConvertSidToStringSidW.argtypes = [LPVOID, ct.POINTER(LPWSTR)]
    api.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        LPCWSTR, DWORD, ct.POINTER(LPVOID), LPVOID,
    ]
    api.GetSecurityInfo.argtypes = [
        HANDLE, ct.c_int, DWORD, ct.POINTER(LPVOID), LPVOID, LPVOID, LPVOID, ct.POINTER(LPVOID),
    ]
    api.GetSecurityInfo.restype = DWORD
    api.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
        LPVOID, DWORD, DWORD, ct.POINTER(LPWSTR), LPVOID,
    ]
    kernel.CreateFileW.argtypes = [
        LPCWSTR, DWORD, DWORD, ct.POINTER(_SecurityAttributes), DWORD, DWORD, HANDLE,
    ]
    kernel.CreateFileW.restype = HANDLE
    kernel.CloseHandle.argtypes = [HANDLE]
    kernel.LocalFree.argtypes = [LPVOID]
    kernel.LocalFree.restype = LPVOID
    return api, kernel


def _sid_text(sid: LPVOID) -> str:
    api, kernel = _libraries()
    sid_string = LPWSTR()
    if not api.ConvertSidToStringSidW(sid, ct.byref(sid_string)):
        raise ct.WinError(ct.get_last_error())
    try:
        return sid_string.value
    finally:
        kernel.LocalFree(sid_string)


def _user() -> str:
    api, _ = _libraries()
    # GetCurrentThreadEffectiveToken() is a pseudo-handle in the Windows SDK.
    effective_token, token_user = HANDLE(-6), 1
    size = DWORD()
    api.GetTokenInformation(effective_token, token_user, None, 0, ct.byref(size))
    if not size.value:
        raise ct.WinError(ct.get_last_error())
    data = ct.create_string_buffer(size.value)
    if not api.GetTokenInformation(effective_token, token_user, data, size, ct.byref(size)):
        raise ct.WinError(ct.get_last_error())
    # The first field in TOKEN_USER is the user's SID pointer.
    return _sid_text(LPVOID.from_buffer(data))


def create_private(path: Path) -> int:
    """Create a fresh file with a protected DACL before any token bytes are written."""
    import msvcrt

    api, kernel = _libraries()
    user = _user()
    spec = f"O:{user}D:P(A;;FA;;;{user})"
    descriptor = LPVOID()
    if not api.ConvertStringSecurityDescriptorToSecurityDescriptorW(spec, 1, ct.byref(descriptor), None):
        raise ct.WinError(ct.get_last_error())
    try:
        attrs = _SecurityAttributes(ct.sizeof(_SecurityAttributes), descriptor, False)
        write_and_inspect = 0x40000000 | 0x20000  # GENERIC_WRITE | READ_CONTROL
        handle = kernel.CreateFileW(str(path), write_and_inspect, 0, ct.byref(attrs), 1, 0, None)
        if handle == HANDLE(-1).value:
            raise ct.WinError(ct.get_last_error())
    finally:
        kernel.LocalFree(descriptor)
    try:
        return msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY | os.O_NOINHERIT)
    except OSError:
        kernel.CloseHandle(handle)
        path.unlink(missing_ok=True)
        raise


def check_private(fd: int) -> None:
    """Require the caller as owner and sole grantee, with inheritance disabled."""
    import msvcrt

    api, kernel = _libraries()
    owner, descriptor = LPVOID(), LPVOID()
    owner_and_acl = 1 | 4  # OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION
    result = api.GetSecurityInfo(msvcrt.get_osfhandle(fd), 1, owner_and_acl, ct.byref(owner),
                                 None, None, None, ct.byref(descriptor))
    if result:
        raise ct.WinError(result)
    sddl = LPWSTR()
    try:
        if not owner or _sid_text(owner) != _user():
            raise PermissionError("The token file must be owned by the current Windows account")
        if not api.ConvertSecurityDescriptorToStringSecurityDescriptorW(
            descriptor, 1, owner_and_acl, ct.byref(sddl), None
        ):
            raise ct.WinError(ct.get_last_error())
        # Windows may abbreviate a well-known SID. Compare the one explicit
        # allow entry with its own canonical owner spelling. P blocks inheritance.
        if not re.fullmatch(r"O:([A-Z0-9-]+)D:P(?:AR)?(?:AI)?\(A;;[A-Za-z0-9]+;;;\1\)", sddl.value):
            raise PermissionError("The token file must grant access only to its owner. Sign in again to replace it.")
    finally:
        kernel.LocalFree(sddl)
        kernel.LocalFree(descriptor)
