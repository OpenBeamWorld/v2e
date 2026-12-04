# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Measure a stationary, arbitrarily oriented cylinder from two calibrated views.

Supply two NPZ files, one per camera, containing a 3x4 metric projection, a
binary mask and a held_mask, plus distinct scalar frame_id and held_frame_id.
Pixel coordinates use OpenCV pixel centres. The two cameras share one world
frame with +Z up. A pair of independently sampled early video frames is useful
for a stationary object before pickup.

    python -m openbeam_v2e.reconstruct.stereo_cylinder left.npz right.npz

The lowest surface height describes the measured object. Establish its actual
support from separate observations before placing it in a physics scene.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .silhouette import iou


_AZIMUTH = np.arange(64) * (2 * np.pi / 64)
_ANGLES = np.arange(24) * (2 * np.pi / 24)
_DIRECTIONS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


def _outline(mask, camera_id):
    import cv2

    values = np.asarray(mask)
    if values.ndim != 2 or min(values.shape, default=0) < 4 or not np.isfinite(values).all():
        raise ValueError(f"{camera_id} needs a finite two-dimensional foreground mask")
    foreground = np.ascontiguousarray(values != 0, dtype=np.uint8)
    if foreground[0].any() or foreground[-1].any() or foreground[:, 0].any() or foreground[:, -1].any():
        raise ValueError(f"{camera_id} cylinder silhouette touches the image boundary")
    contours = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not contours:
        raise ValueError(f"{camera_id} has no foreground")
    boundary = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(boundary) < 6 or min(np.ptp(boundary, axis=0)) < 2:
        raise ValueError(f"{camera_id} has insufficient cylinder silhouette extent")
    count, _labels, components, _centres = cv2.connectedComponentsWithStats(foreground)
    if count > 2 and components[1:, cv2.CC_STAT_AREA].max() < 0.87 * foreground.sum():
        raise ValueError(f"{camera_id} contains multiple foreground objects")
    hull = cv2.convexHull(boundary).reshape(-1, 2)
    centre = np.argwhere(foreground).mean(axis=0)[::-1]
    # The long image axis is a line. Its projection back into 3D is a plane.
    _, _, directions = np.linalg.svd(boundary - boundary.mean(axis=0), full_matrices=False)
    normal = directions[1]
    return {
        "mask": foreground,
        "centre": centre,
        "line": np.r_[normal, -normal @ boundary.mean(axis=0)],
        "support": (hull @ _DIRECTIONS.T).max(axis=0),
        "diameter": float(np.ptp(boundary, axis=0).max()),
    }


def _view(record):
    projection = np.asarray(record["projection"], dtype=float)
    if projection.shape != (3, 4) or not np.isfinite(projection).all() or np.linalg.matrix_rank(projection[:, :3]) < 3:
        raise ValueError("Each camera needs a finite nonsingular metric 3x4 projection")
    if record["frame_id"] == record["held_frame_id"]:
        raise ValueError("Training and held masks must come from distinct source frames")
    train = _outline(record["mask"], record["id"])
    held = _outline(record["held_mask"], record["id"])
    if train["mask"].shape != held["mask"].shape:
        raise ValueError("Training and held masks must use the same camera grid")
    return projection, train, held


def _axis(params):
    yaw, pitch = params[3:5]
    return np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])


def _surface(params):
    axis = _axis(params)
    reference = [1, 0, 0] if abs(axis[2]) > 0.8 else [0, 0, 1]
    basis = np.cross(axis, reference)
    basis /= np.linalg.norm(basis)
    radii = params[6] * (
        np.cos(_AZIMUTH)[:, None] * basis + np.sin(_AZIMUTH)[:, None] * np.cross(axis, basis)
    )
    half_length = axis * params[5] / 2
    return np.vstack((params[:3] - half_length + radii, params[:3] + half_length + radii))


def _pixels(vertices, projection):
    image = vertices @ projection[:, :3].T + projection[:, 3]
    if (image[:, 2] <= 0).any():
        return None
    return image[:, :2] / image[:, 2:]


def _fit(projections, outlines, size_hint, length_range, radius_range):
    import cv2

    centroids = [summary["centre"][:, None] for summary in outlines]
    hom = cv2.triangulatePoints(*projections, *centroids)[:, 0]
    if abs(hom[3]) < 1e-10:
        raise ValueError("The two silhouette centres cannot be triangulated")
    centre = hom[:3] / hom[3]
    eyes = [-np.linalg.solve(p[:, :3], p[:, 3]) for p in projections]
    rays = [centre - eye for eye in eyes]
    if min(np.linalg.norm(ray) for ray in rays) < 1e-9:
        raise ValueError("Estimated cylinder centre coincides with a camera")
    stereo_angle = np.linalg.norm(np.cross(*(ray / np.linalg.norm(ray) for ray in rays)))
    if stereo_angle < np.sin(np.deg2rad(2)) or any(_pixels(centre[None, :], p) is None for p in projections):
        raise ValueError("Cylinder measurements need separate, nonparallel forward camera rays")

    plane_normals = [(p.T @ outline["line"])[:3] for p, outline in zip(projections, outlines)]
    guess_axis = np.cross(*plane_normals)
    norm = np.linalg.norm(guess_axis)
    guess_axis = guess_axis / norm if norm > 1e-10 else np.array([1., 0., 0.])
    if guess_axis[2] < 0:
        guess_axis *= -1
    yaw = np.arctan2(guess_axis[1], guess_axis[0])
    pitch = np.arcsin(np.clip(guess_axis[2], -1, 1))
    window = max(0.16, 0.64 * length_range[1], 2 * radius_range[1])
    lower = np.r_[centre - window, -2 * np.pi, -np.pi / 2, length_range[0], radius_range[0]]
    upper = np.r_[centre + window, 2 * np.pi, np.pi / 2, length_range[1], radius_range[1]]

    def errors(params):
        points = _surface(params)
        residuals = []
        for projection, outline in zip(projections, outlines):
            uv = _pixels(points, projection)
            if uv is None:
                return np.full(2 * len(_DIRECTIONS), 1e3)
            extent = (uv @ _DIRECTIONS.T).max(axis=0)
            residuals.append((extent - outline["support"]) / max(12, outline["diameter"]))
        return np.concatenate(residuals)

    orientations = ((yaw, pitch), (yaw, pitch + 0.33), (yaw, pitch - 0.33), (0, 1.5), (0, 0), (np.pi / 2, 0))
    fitted = []
    for azimuth, elevation in orientations:
        initial = np.r_[centre, azimuth, elevation, size_hint]
        initial = np.clip(initial, np.nextafter(lower, upper), np.nextafter(upper, lower))
        solution = least_squares(errors, initial, bounds=(lower, upper), loss="soft_l1", f_scale=0.025, max_nfev=110)
        if solution.success:
            fitted.append((float(np.mean(errors(solution.x) ** 2)), solution.x))
    if not fitted:
        raise ValueError("The calibrated cylinder fit did not converge")
    return min(fitted, key=lambda fit: fit[0])[1]


def _agreement(params, projections, outlines):
    import cv2

    values = []
    for projection, outline in zip(projections, outlines):
        uv = _pixels(_surface(params), projection)
        if uv is None:
            values.append(0.0)
            continue
        predicted = np.zeros_like(outline["mask"])
        cv2.fillConvexPoly(predicted, cv2.convexHull(np.rint(uv).astype(np.int32)), 1)
        values.append(float(iou(predicted, outline["mask"])))
    return values


def measure_stereo_cylinder(
    observations, *, initial_length_m=0.1, initial_radius_m=0.01,
    length_range_m=(0.02, 0.25), radius_range_m=(0.003, 0.07),
):
    """Fit a finite round cylinder, with a separate fit and reprojection for the held frames.

    Each view has id, projection, mask, held_mask, frame_id and held_frame_id.
    The shape hints only initialize the search. Adjust its metric bounds for
    objects beyond the default sizes for small tools and containers.
    """
    records = list(observations)
    if len(records) != 2 or len({r["id"] for r in records}) != 2:
        raise ValueError("Provide exactly two uniquely identified calibrated views")
    hint = np.array([initial_length_m, initial_radius_m])
    bounds = np.asarray([length_range_m, radius_range_m], dtype=float)
    if (bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] <= 0)
            or np.any(bounds[:, 1] <= bounds[:, 0]) or not np.isfinite(hint).all() or np.any(hint <= 0)):
        raise ValueError("Cylinder size hints and increasing metric ranges must be positive and finite")
    projections, train, held = zip(*(_view(r) for r in records))
    first, second = [_fit(projections, masks, hint, bounds[0], bounds[1]) for masks in (train, held)]
    axis = _axis(first)
    if axis[2] < 0:
        axis *= -1
    yaw_error = float(np.rad2deg(np.arccos(np.clip(abs(axis @ _axis(second)), 0, 1))))
    position_error = float(np.linalg.norm(first[:3] - second[:3]))
    size_error = abs(first[5:] - second[5:]) / np.maximum(first[5:], second[5:])
    initial_iou = _agreement(first, projections, train)
    held_iou = _agreement(first, projections, held)
    held_refit_iou = _agreement(second, projections, held)
    low_z = first[2] - abs(axis[2]) * first[5] / 2 - np.sqrt(max(0.0, 1.0 - axis[2] ** 2)) * first[6]
    # A bound-limited answer can look repeatable when the silhouette wants a larger or smaller solid.
    limited = np.any(np.minimum(first[5:] - bounds[:, 0], bounds[:, 1] - first[5:]) <= 1e-6)
    return {
        "centre_m": first[:3].tolist(),
        "axis": axis.tolist(),
        "length_m": float(first[5]),
        "radius_m": float(first[6]),
        "lowest_surface_z_m": float(low_z),
        "independent_centre_difference_m": position_error,
        "independent_axis_difference_deg": yaw_error,
        "independent_relative_size_difference": size_error.tolist(),
        "views": [
            {"id": r["id"], "training_iou": a, "held_iou": b, "independent_fit_iou": c}
            for r, a, b, c in zip(records, initial_iou, held_iou, held_refit_iou)
        ],
        "source_checks_passed": bool(
            not limited and min(initial_iou + held_iou + held_refit_iou) >= 0.75
            and position_error <= 0.008 and yaw_error <= 10 and size_error.max() <= 0.12
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", nargs=2, type=Path)
    parser.add_argument("--initial-length-m", type=float, default=0.1)
    parser.add_argument("--initial-radius-m", type=float, default=0.01)
    parser.add_argument("--length-range-m", nargs=2, type=float, default=(0.02, 0.25))
    parser.add_argument("--radius-range-m", nargs=2, type=float, default=(0.003, 0.07))
    args = parser.parse_args()
    views = []
    for path in args.views:
        with np.load(path, allow_pickle=False) as snap:
            views.append({
                "id": str(path), "projection": snap["projection"], "mask": snap["mask"],
                "held_mask": snap["held_mask"], "frame_id": snap["frame_id"].item(),
                "held_frame_id": snap["held_frame_id"].item(),
            })
    print(json.dumps(measure_stereo_cylinder(
        views, initial_length_m=args.initial_length_m, initial_radius_m=args.initial_radius_m,
        length_range_m=args.length_range_m, radius_range_m=args.radius_range_m,
    ), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
