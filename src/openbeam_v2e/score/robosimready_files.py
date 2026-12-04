# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Read the submitted asset files bundled beside a RoboSimReady evaluator report."""
import hashlib


def submission_inventory(report_dir):
    """Return the complete relative path to SHA-256 map, or None if files were not supplied."""
    directory = report_dir / "submission"
    if directory.is_symlink() or not directory.resolve().is_relative_to(report_dir):
        raise ValueError("submission directory is a symbolic link or escapes its report directory")
    if not directory.exists():
        return None
    if not directory.is_dir():
        raise ValueError("expected a submission directory")
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(directory):
            raise ValueError("submission contains a symbolic link or escaping path")
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                files[path.relative_to(directory).as_posix()] = digest.hexdigest()
        elif not path.is_dir():
            raise ValueError("submission contains a non-regular file")
    return files
