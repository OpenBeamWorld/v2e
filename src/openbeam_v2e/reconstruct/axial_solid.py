# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Measure an upright solid of revolution from segmented, calibrated photographs.

Each view contains a binary foreground mask and a 3x4 pinhole projection in
checkerboard units, with Z=0 on the support plane and positive Z above it.
The object may have moved horizontally between photos. The most overhead
view is held out for dimension fitting; only its XY position is estimated.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .geom import plane_coordinates
from .silhouette import iou

_BOTTLE_LEVELS = np.array([0.0, 0.14, 0.57, 0.79, 0.95, 1.0])
_AZIMUTH = np.linspace(0.0, 2 * np.pi, 48, endpoint=False)
_ANGLES = np.linspace(0.0, 2 * np.pi, 32, endpoint=False)
_SUPPORT_AXES = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


def _profile(params, kind):
    if kind == "ellipsoid":
        latitude = np.linspace(-np.pi / 2, np.pi / 2, 17)
        return params[0] * np.cos(latitude), (1 + np.sin(latitude)) * params[-1] / 2
    if kind == "cylinder":
        return np.repeat(params[0], 2), np.array([0.0, params[-1]])
    return params[:-1], params[-1] * _BOTTLE_LEVELS


def _screen_points(camera, params, kind, xy):
    radii, heights = _profile(params, kind)
    xx = radii[:, None] * np.cos(_AZIMUTH) + xy[0]
    yy = radii[:, None] * np.sin(_AZIMUTH) + xy[1]
    zz = np.broadcast_to(heights[:, None], xx.shape)
    vertices = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    projected = vertices @ camera[:, :3].T + camera[:, 3]
    return projected[:, :2] / np.maximum(projected[:, 2:], 0.1)


def _view(record):
    import cv2

    camera = np.asarray(record["projection"], dtype=float)
    mask = np.asarray(record["mask"])
    if (
        camera.shape != (3, 4)
        or not np.isfinite(camera).all()
        or np.linalg.matrix_rank(camera[:, :3]) < 3
    ):
        raise ValueError("Each view needs a finite, nonsingular 3x4 projection")
    if mask.ndim != 2 or min(mask.shape, default=0) < 2 or not np.isfinite(mask).all():
        raise ValueError("Each view needs a finite two-dimensional mask")
    mask = np.ascontiguousarray(mask != 0, dtype=np.uint8)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        raise ValueError("No foreground in source mask")
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 3 or min(np.ptp(contour, axis=0)) < 2:
        raise ValueError("The foreground must span both image axes")
    boundary = cv2.convexHull(contour.astype(np.float32)).reshape(-1, 2)
    midpoint = (contour.min(axis=0) + contour.max(axis=0)) / 2
    eye = -np.linalg.solve(camera[:, :3], camera[:, 3])
    floor = plane_coordinates(camera, [contour.mean(axis=0)], 0.0)[0]
    elevation = abs(eye[2]) / max(np.linalg.norm(eye - np.r_[floor, 0.0]), 1e-6)
    return dict(
        id=record["id"],
        camera=camera,
        mask=mask,
        midpoint=midpoint,
        elevation=elevation,
        diameter=float(np.ptp(contour, axis=0).max()),
        support=(boundary @ _SUPPORT_AXES.T).max(axis=0),
    )


def _residual(params, xy, kind, view):
    uv = _screen_points(view["camera"], params, kind, xy)
    return (uv @ _SUPPORT_AXES.T).max(axis=0) - view["support"]


def fit_axial_solid(kind, observations, board_pitch_m):
    """Return the metric surface profile and independent silhouette agreement."""
    import cv2

    if kind not in ("bottle", "ellipsoid", "cylinder"):
        raise ValueError("Expected bottle, ellipsoid or cylinder")
    if not np.isfinite(board_pitch_m) or board_pitch_m <= 0.0:
        raise ValueError("board_pitch_m must be positive and finite")
    views = sorted(
        (_view(record) for record in observations), key=lambda view: view["elevation"]
    )
    if len(views) < 2 or len({view["id"] for view in views}) != len(views):
        raise ValueError("Provide at least two uniquely identified views")
    train, held = views[:-1], views[-1]
    initial = np.r_[np.full(6, 2.0), 6.0] if kind == "bottle" else np.array([2.0, 4.0])
    n = len(initial)

    def place(view, height):
        return plane_coordinates(view["camera"], [view["midpoint"]], height / 2)[0]

    def training(params):
        residuals = [
            _residual(params[:n], params[n + 2 * i : n + 2 * i + 2], kind, view)
            for i, view in enumerate(train)
        ]
        if kind == "bottle":
            residuals.append(0.6 * np.diff(params[: n - 1], 2))
        return np.concatenate(residuals)

    xy = [place(view, initial[-1]) for view in train]
    lower = np.r_[np.full(n, 0.1), np.full(2 * len(train), -100.0)]
    upper = np.r_[np.full(n, 30.0), np.full(2 * len(train), 100.0)]
    fitted = least_squares(
        training,
        np.concatenate([initial, *xy]),
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=2,
        max_nfev=400,
    )
    if not fitted.success:
        raise ValueError("Silhouette fit did not converge")
    params = fitted.x[:n]
    validation = least_squares(
        lambda at: _residual(params, at, kind, held),
        place(held, params[-1]),
        loss="soft_l1",
        max_nfev=150,
    )
    if not validation.success:
        raise ValueError("Held-out placement did not converge")
    offsets = [*fitted.x[n:].reshape(-1, 2), validation.x]
    measurements = []
    for view, offset in zip(views, offsets):
        uv = _screen_points(view["camera"], params, kind, offset)
        hull = cv2.convexHull(uv.astype(np.float32))
        predicted = np.zeros_like(view["mask"])
        cv2.fillConvexPoly(predicted, np.rint(hull).astype(np.int32), 1)
        errors = _residual(params, offset, kind, view)
        measurements.append(
            dict(
                id=view["id"],
                held_out=view is held,
                iou=float(iou(predicted, view["mask"])),
                relative_rms=float(np.sqrt(np.mean(errors**2)) / view["diameter"]),
            )
        )
    radii, heights = _profile(params, kind)
    return dict(
        kind=kind,
        height_m=float(params[-1] * board_pitch_m),
        max_radius_m=float(radii.max() * board_pitch_m),
        radii_m=(radii * board_pitch_m).tolist(),
        heights_m=(heights * board_pitch_m).tolist(),
        views=measurements,
        source_checks_passed=all(
            v["iou"] >= 0.89 and v["relative_rms"] < 0.035 for v in measurements
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["ellipsoid", "cylinder", "bottle"])
    parser.add_argument(
        "views",
        nargs="+",
        type=Path,
        help="One NPZ with mask and projection arrays per camera",
    )
    parser.add_argument("--board-pitch-m", required=True, type=float)
    args = parser.parse_args()
    observations = []
    for file in args.views:
        with np.load(file, allow_pickle=False) as inp:
            observations.append(
                dict(id=str(file), mask=inp["mask"], projection=inp["projection"])
            )
    print(
        json.dumps(
            fit_axial_solid(args.kind, observations, args.board_pitch_m),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
