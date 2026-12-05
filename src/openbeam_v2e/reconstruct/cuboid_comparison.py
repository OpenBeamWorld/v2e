# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Compare the deployed geometry of two supported cuboids on independent image contours."""

from __future__ import annotations

import numpy as np


def _points(values, columns, name, *, count=None):
    points = np.asarray(values, dtype=float)
    if points.ndim != 2 or points.shape[1] != columns or not np.isfinite(points).all():
        raise ValueError(f"{name} must contain finite {columns}-coordinate points")
    if count is not None and len(points) != count:
        raise ValueError(f"{name} requires {count} corners")
    return points


def _hull(points):
    import cv2

    if len(points) < 3:
        raise ValueError("A silhouette needs at least three visible points")
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
    if cv2.contourArea(hull) < 1:
        raise ValueError("The observed silhouette spans less than one square pixel")
    return hull


def _project(corners, projection, shift):
    uv = corners @ projection[:, :3].T + projection[:, 3]
    if np.any(uv[:, 2] <= 1e-8):
        raise ValueError("Every cuboid corner must be in front of both cameras")
    return _hull(uv[:, :2] / uv[:, 2, None] + shift)


def _agreement(a, b, directions):
    import cv2

    intersect, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - intersect
    edge_difference = np.abs(
        (a @ directions.T).max(axis=0) - (b @ directions.T).max(axis=0)
    )
    return float(intersect / union), float(edge_difference.mean())


def compare_supported_cuboids(parent_corners_m, candidate_corners_m, views):
    """Compare two actual world-space boxes using two separately calibrated, held views.

    Each view supplies a 3-by-4 metric projection, initial and held source pixel hulls,
    and distinct frame IDs. An optional fixed image shift comes from an independent
    calibration object. Inputs use the actual deployed corners including any floor
    constraint. Each camera must improve in IoU and mean directional boundary error
    by more than the change between its two observed outlines.
    """
    parent = _points(parent_corners_m, 3, "parent_corners_m", count=8)
    candidate = _points(candidate_corners_m, 3, "candidate_corners_m", count=8)
    views = list(views)
    if len(views) != 2 or views[0]["id"] == views[1]["id"]:
        raise ValueError("Supply two distinct calibrated camera views")
    angles = np.arange(32) * 2 * np.pi / 32
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    centers = []
    records = []
    for view in views:
        projection = np.asarray(view["projection"], dtype=float)
        if (
            projection.shape != (3, 4)
            or not np.isfinite(projection).all()
            or np.linalg.matrix_rank(projection[:, :3]) < 3
        ):
            raise ValueError(
                "Each camera needs a finite, nondegenerate 3-by-4 projection"
            )
        centers.append(np.linalg.solve(projection[:, :3], -projection[:, 3]))
        shift = np.asarray(view.get("shift_px", [0, 0]), dtype=float)
        if shift.shape != (2,) or not np.isfinite(shift).all():
            raise ValueError(
                "The external image shift needs two finite pixel coordinates"
            )
        if view["frame_id"] == view["held_frame_id"]:
            raise ValueError("Each camera needs two different source frames")
        fit = _hull(_points(view["outline_px"], 2, "outline_px"))
        held = _hull(_points(view["held_outline_px"], 2, "held_outline_px"))
        repeat, motion = _agreement(fit, held, directions)
        parent_iou, parent_error = _agreement(
            _project(parent, projection, shift), held, directions
        )
        candidate_iou, candidate_error = _agreement(
            _project(candidate, projection, shift), held, directions
        )
        iou_noise = max(0.025, 1 - repeat)
        edge_noise = max(0.28, motion)
        records.append(
            {
                "camera": view["id"],
                "frame_id": view["frame_id"],
                "held_frame_id": view["held_frame_id"],
                "parent_iou": parent_iou,
                "candidate_iou": candidate_iou,
                "uncertainty_iou": iou_noise,
                "parent_edge_mae_px": parent_error,
                "candidate_edge_mae_px": candidate_error,
                "uncertainty_edge_px": edge_noise,
                "improved": candidate_iou - parent_iou > iou_noise
                and parent_error - candidate_error > edge_noise,
            }
        )
    if np.linalg.norm(centers[0] - centers[1]) < 1e-5:
        raise ValueError("Two distinct physical camera locations are required")
    return {"accepted": all(r["improved"] for r in records), "views": records}
