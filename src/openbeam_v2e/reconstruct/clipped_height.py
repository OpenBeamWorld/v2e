# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0

"""Estimate a minimum visible height from repeated, partly cropped observations."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

from .geom import Camera, intersect_plane


def _view(camera: Camera, mask: ArrayLike, margin: int, *, cropped: bool):
    values = np.asarray(mask)
    if values.shape != (camera.height, camera.width) or values.dtype.kind not in "buif":
        raise ValueError("Each region mask must match its camera's image dimensions")
    if not values.size or not np.isfinite(values).all() or values.min() < 0:
        raise ValueError("Region masks must contain finite, nonnegative samples")
    region = values > 0
    if region[0].any() != cropped or region[-1].any() or region[:, [0, -1]].any():
        raise ValueError("Supply a complete overhead region and side regions cropped only at the top")
    if (
        not np.isfinite(camera.centre).all()
        or not np.allclose(camera.R_cw @ camera.R_cw.T, np.eye(3), atol=1e-7)
        or np.linalg.det(camera.R_cw) < 0
    ):
        raise ValueError("Each view needs a finite, right-handed camera pose")
    k = camera.intrinsics
    if min(k.fx, k.fy) <= 0 or not np.isfinite([k.fx, k.fy, k.cx, k.cy, k.k1, k.k2]).all():
        raise ValueError("Each camera needs finite intrinsics and positive focal lengths")

    core = region
    if margin:
        if margin >= min(region.shape):
            raise ValueError("The pixel margin exceeds the available image extent")
        core = ndimage.binary_erosion(region, iterations=margin, border_value=int(cropped))
        region = ndimage.maximum_filter(region, size=2 * margin + 1)
    pixels = np.argwhere(core)[:, ::-1]
    if len(pixels) < 32 or (cropped and not core[0].any()):
        raise ValueError("Insufficient interior evidence at the image boundary")
    return camera, camera.rays(pixels), region


def _minimum(source, target, heights, *, allow_crop):
    camera, rays, _ = source
    other, _, region = target
    first = np.full(len(rays), np.inf)
    clipped = np.zeros(len(rays), bool)
    for z in heights:
        indices = np.flatnonzero(~np.isfinite(first))
        if not len(indices):
            break
        points, distance = intersect_plane(camera.centre, rays[indices], offset=z)
        uv, depth = other.project(points)
        x, y = np.rint(uv).T
        usable = np.isfinite(distance) & (depth > 0) & (x >= 0) & (x < other.width)
        visible = np.flatnonzero(usable & (y >= 0) & (y < other.height))
        matches = region[y[visible].astype(int), x[visible].astype(int)]
        first[indices[visible[matches]]] = z
        if allow_crop:
            outside = indices[usable & (y < 0)]
            first[outside] = z
            clipped[outside] = True

    required = int(np.ceil(0.98 * len(first)))
    minimum = float(np.partition(first, required - 1)[required - 1])
    if not np.isfinite(minimum):
        raise ValueError("Fewer than 98 percent of interior rays agree across views")
    if minimum <= heights[0] or minimum >= heights[-1]:
        raise ValueError("Height search ends at the estimated boundary")
    selected = first <= minimum
    return {
        "minimum_m": minimum,
        "rays": len(first),
        "observed": int(np.count_nonzero(selected & ~clipped)),
        "above_crop": int(np.count_nonzero(selected & clipped)),
    }


def measure_clipped_height(
    overhead: tuple[Camera, ArrayLike],
    sides: Sequence[tuple[Camera, ArrayLike]],
    heights_m: ArrayLike,
    *,
    margin_px: int = 3,
) -> dict:
    """Return the least sampled height consistent with repeated visible top regions.

    Masks select the same identifiable material in all cameras. World Z=0 is
    the support plane. Each side supplies a separate check against the complete
    overhead footprint. Points beyond a cropped upper edge are unobserved.
    The returned estimate depends on the sampling interval, camera calibration
    and mask margin. The hidden extent remains unknown.
    """
    heights = np.asarray(heights_m, float)
    if heights.ndim != 1 or heights.size < 3 or not np.isfinite(heights).all():
        raise ValueError("Supply increasing, finite world heights in metres")
    if heights[0] < 0 or np.any(np.diff(heights) <= 0):
        raise ValueError("Heights must start above or at the floor and strictly increase")
    if len(sides) < 2:
        raise ValueError("At least two independent cropped side views are required")
    if isinstance(margin_px, bool) or not isinstance(margin_px, (int, np.integer)) or margin_px < 0:
        raise ValueError("margin_px must be a nonnegative integer")
    margin_px = int(margin_px)

    top = _view(*overhead, margin_px, cropped=False)
    if top[0].centre[2] <= heights[-1]:
        raise ValueError("The overhead camera must be above the height search")
    camera_views = [top] + [_view(*view, margin_px, cropped=True) for view in sides]
    directions = []
    centres = []
    for camera, rays, _ in camera_views:
        direction = np.mean(rays, axis=0)
        direction /= np.linalg.norm(direction)
        if any(np.linalg.norm(camera.centre - c) < 1e-6 for c in centres) or any(
            np.dot(direction, d) > np.cos(np.deg2rad(5)) for d in directions
        ):
            raise ValueError("Camera views lack an independent angular baseline")
        directions.append(direction)
        centres.append(camera.centre)

    pairs = []
    for side in camera_views[1:]:
        forward = _minimum(top, side, heights, allow_crop=True)
        reverse = _minimum(side, top, heights, allow_crop=False)
        pairs.append(
            {
                "minimum_m": max(forward["minimum_m"], reverse["minimum_m"]),
                "overhead_to_side": forward,
                "side_to_overhead": reverse,
            }
        )
    limits = [pair["minimum_m"] for pair in pairs]
    spread = max(limits) / min(limits) - 1
    if spread > 0.05:
        raise ValueError("Independent minimum heights differ by more than five percent")
    return {
        "minimum_visible_height_m": max(limits),
        "relative_spread": spread,
        "max_sampling_step_m": float(np.diff(heights).max()),
        "margin_px": int(margin_px),
        "pairs": pairs,
    }
