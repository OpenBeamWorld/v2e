# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Estimate the dimensions of an upright rectangular solid from two calibrated photos.

Camera projection matrices are 3 by 4, use the same board-unit scale, and place
the support plane at Z=0 with positive Z above it. Each camera may have its own
board origin and orientation. Positive camera depth denotes points in view.
The first image marks a basal corner, its two neighbours and the corner above it. The second marks an upper corner, its two
neighbours, and the corner below it. Coordinates are full-image (u, v) pixels.
Measured checkerboard pitch sets the length scale. The result includes residuals
for deciding whether to use the dimensions in a typed rigid part.

Run python -m openbeam_v2e.reconstruct.cuboid measurements.json. The input has
board_pitch_m and two objects, training and validation. Each provides projection,
corners_px and calibration_rms_px (checkerboard fit error, in pixels). A missing
calibration error leaves the dimensions available and fails source acceptance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _array(values, shape, name):
    array = np.asarray(values, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must have shape {shape} and finite values")
    return array


def _on_plane(camera, pixels, height):
    transform = camera[:, [0, 1, 3]].copy()
    transform[:, 2] += height * camera[:, 2]
    homogeneous = np.linalg.solve(transform, np.column_stack((pixels, np.ones(len(pixels)))).T).T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-12):
        raise ValueError("source landmark lies on the plane horizon")
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def _pixel(camera, xy, height):
    image = camera @ np.r_[xy, height, 1.]
    if image[2] <= 0:
        raise ValueError("landmark lies behind the camera")
    return image[:2] / image[2]


def _footprint(points):
    edges = points[1:] - points[0]
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= 0):
        raise ValueError("a marked side has zero length")
    cosine = np.dot(edges[0], edges[1]) / np.prod(lengths)
    angle = float(np.rad2deg(np.arccos(np.clip(cosine, -1., 1.))))
    return np.sort(lengths), angle


def fit_cuboid(training, validation, board_pitch_m):
    """Return XYZ side lengths in metres and independent photo residuals."""
    if not np.isfinite(board_pitch_m) or board_pitch_m <= 0:
        raise ValueError("board_pitch_m must be positive and finite")
    camera = _array(training["projection"], (3, 4), "training projection")
    landmarks = _array(training["corners_px"], (4, 2), "training corners")
    second = _array(validation["projection"], (3, 4), "validation projection")
    other = _array(validation["corners_px"], (4, 2), "validation corners")
    try:
        floor = _on_plane(camera, landmarks[:3], 0.)
        base = camera @ np.r_[floor[0], 0., 1.]
        vertical = camera[:, 2]
        a = vertical[:2] - landmarks[3] * vertical[2]
        if np.dot(a, a) < 1e-12:
            raise ValueError("vertical extent is unobservable in the training view")
        height = np.dot(a, landmarks[3] * base[2] - base[:2]) / np.dot(a, a)
        if height <= 0:
            raise ValueError("upper landmark must be above the support plane")
        train_size, train_angle = _footprint(floor)
        top = _on_plane(second, other[:3], height)
        check_size, check_angle = _footprint(top)
        size = np.r_[train_size[::-1], height] * board_pitch_m
        train_error = np.linalg.norm(_pixel(camera, floor[0], height) - landmarks[3])
        check_error = np.linalg.norm(_pixel(second, top[0], 0.) - other[3])
        side_error = np.abs(check_size - train_size) / train_size
    except np.linalg.LinAlgError as exc:
        raise ValueError("camera projection is singular on the support plane") from exc
    return {"size_m": size.tolist(), "training_angle_deg": train_angle,
            "validation_angle_deg": check_angle, "training_vertical_error_px": float(train_error),
            "validation_vertical_error_px": float(check_error),
            "validation_side_relative_errors": side_error.tolist()}


def check_source_fit(result, training_rms_px, validation_rms_px):
    """Apply the two-view tabletop cuboid acceptance criteria to a measured fit.

    Rigid tabletop objects in this profile span 5–600 mm. Camera RMS values
    come from independent checkerboard pixel fits. The validation image's
    marked corners must agree with the dimensions inferred from training.
    """
    failures = []
    for name, value in (("training", training_rms_px), ("validation", validation_rms_px)):
        if value is None or not np.isfinite(value) or not 0 <= value <= 2:
            failures.append(f"{name}_camera_calibration")
    size = _array(result["size_m"], (3,), "size_m")
    if np.any((size < .005) | (size > .600)):
        failures.append("tabletop_dimensions")
    for name in ("training", "validation"):
        if not 75 <= result[f"{name}_angle_deg"] <= 105:
            failures.append(f"{name}_corner_angle")
    if not 0 <= result["training_vertical_error_px"] <= 6:
        failures.append("training_vertical_alignment")
    if not 0 <= result["validation_vertical_error_px"] <= 8:
        failures.append("validation_vertical_alignment")
    relative_errors = _array(result["validation_side_relative_errors"], (2,), "side errors")
    if np.any((relative_errors < 0) | (relative_errors > .25)):
        failures.append("validation_side_lengths")
    return {"accepted": not failures, "failed_checks": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    args = parser.parse_args()
    source = json.loads(args.measurements.read_text(encoding="utf-8"))
    result = fit_cuboid(source["training"], source["validation"], source["board_pitch_m"])
    result["source_validation"] = check_source_fit(
        result, source["training"].get("calibration_rms_px"), source["validation"].get("calibration_rms_px")
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
