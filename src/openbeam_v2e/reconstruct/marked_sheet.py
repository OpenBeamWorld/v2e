# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Recover the dimensionless aspect of a hanging marked sheet in a pinhole image."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class MarkedSheet:
    """Relative geometry in the physical marker axes of a planar sheet."""

    focal_px: float
    pitch_ratio: float
    width_over_height: float
    axis_error_deg: float
    vertical_error_deg: float
    obliquity_deg: float


def _homography(value: ArrayLike, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not matrix.any():
        raise ValueError(f"{name} must be a finite, nonsingular 3 by 3 homography")
    matrix = matrix / np.max(np.abs(matrix))
    if np.linalg.matrix_rank(matrix) != 3:
        raise ValueError(f"{name} is singular")
    return matrix


def _angle_between_lines(a: np.ndarray, b: np.ndarray) -> float:
    # Absolute dot product makes the result independent of indexing direction.
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), abs(a @ b))))


def measure_marked_sheet(
    support_to_pixel: ArrayLike,
    sheet_to_pixel: ArrayLike,
    *,
    principal_px: ArrayLike,
    bounds: ArrayLike,
) -> MarkedSheet:
    """Estimate a sheet's physical width/height using an orthogonal support grid.

    Both transforms map homogeneous grid coordinates to undistorted image pixels
    in a common camera. Supply the principal point and the outer sheet bounds
    (left, top, right, bottom) in marker index coordinates. Pixel axes must be
    perpendicular and equally scaled. Neither grid requires equal row and
    column spacing. Assess the angular residuals and repeat on independent
    observations before using a measurement to build a simulation.
    """
    support = _homography(support_to_pixel, "support_to_pixel")
    sheet = _homography(sheet_to_pixel, "sheet_to_pixel")
    principal = np.asarray(principal_px, dtype=float)
    limits = np.asarray(bounds, dtype=float)
    if principal.shape != (2,) or not np.isfinite(principal).all():
        raise ValueError("principal_px must contain two finite pixel coordinates")
    if limits.shape != (4,) or not np.isfinite(limits).all() or np.any(limits[2:] <= limits[:2]):
        raise ValueError("bounds must give an increasing, finite rectangle")
    left, top, right, bottom = limits
    depths = sheet[2] @ [
        [left, right, left, right],
        [top, top, bottom, bottom],
        [1, 1, 1, 1],
    ]
    if depths.min() <= 0 <= depths.max():
        raise ValueError("sheet bounds cross the camera plane")

    # Orthogonal 3D support directions have zero dot product after K inverse.
    # The two vanishing directions are the first columns of the homography.
    directions = support[:, :2]
    if np.any(abs(directions[2]) < 1e-10 * np.linalg.norm(directions, axis=0)):
        raise ValueError("support directions do not constrain focal length")
    centered = directions[:2] / directions[2] - principal[:, None]
    focal_squared = -float(centered[:, 0] @ centered[:, 1])
    if not np.isfinite(focal_squared) or focal_squared <= 0:
        raise ValueError("support and principal point give no positive focal length")
    focal = float(np.sqrt(focal_squared))
    camera = np.diag([focal, focal, 1.0])
    camera[:2, 2] = principal
    normal = np.cross(*np.linalg.solve(camera, directions).T)
    horizontal, vertical, origin = np.linalg.solve(camera, sheet).T
    pitch = float(np.linalg.norm(horizontal) / np.linalg.norm(vertical))
    aspect = pitch * float((right - left) / (bottom - top))
    if not np.isfinite(aspect) or aspect <= 0:
        raise ValueError("sheet aspect is outside finite positive range")
    ray = origin + (left / 2 + right / 2) * horizontal + (top / 2 + bottom / 2) * vertical
    return MarkedSheet(
        focal_px=focal,
        pitch_ratio=pitch,
        width_over_height=aspect,
        axis_error_deg=90.0 - _angle_between_lines(horizontal, vertical),
        vertical_error_deg=_angle_between_lines(normal, vertical),
        obliquity_deg=_angle_between_lines(np.cross(horizontal, vertical), ray),
    )
