# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Recover furniture locations from registered RGB, semantic and depth images."""

import argparse
import json
from pathlib import Path

import numpy as np

from .room_depth import Observation, calibrate_depth, supported_surfaces


def measure_view(frame, *, rgb, depth, classes, camera_matrix, world_from_camera,
                 landmarks_m, furniture_labels):
    """Return independently calibrated surface components in world metres.

    Camera axes are right, down, forward. The 4x4 rigid transform maps camera
    coordinates to world metres. Only entries in furniture_labels are exported.
    """
    import cv2

    rgb, depth, classes = np.asarray(rgb), np.asarray(depth), np.asarray(classes)
    k = np.asarray(camera_matrix, dtype=float)
    pose = np.asarray(world_from_camera, dtype=float)
    points = np.asarray(landmarks_m, dtype=float)
    if depth.ndim != 2 or classes.shape != depth.shape or rgb.shape != (*depth.shape, 3):
        raise ValueError("RGB, depth and integer class images must share their pixel grid")
    if rgb.dtype != np.uint8 or not np.issubdtype(classes.dtype, np.integer):
        raise ValueError("Expected uint8 RGB pixels and integer class IDs")
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError("Expected a camera matrix with positive focal lengths")
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
        raise ValueError("Expected a finite world_from_camera transform")
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1.):
        raise ValueError("Camera orientation must be a proper rotation")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Landmarks must have XYZ coordinates in metres")
    center = pose[:3, 3]
    camera_points = (points-center) @ rotation
    pixel = camera_points @ k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = pixel[:, :2] / pixel[:, 2, None]
    scale = calibrate_depth(depth, uv, camera_points[:, 2])
    if scale is None:
        return [], None
    inverse = np.linalg.inv(k)
    observed = []
    for code in np.unique(classes):
        if int(code) not in furniture_labels:
            continue
        label = furniture_labels[int(code)]
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Furniture classes require a name")
        n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(classes == code), connectivity=8)
        for idx in range(1, n):
            if stats[idx, cv2.CC_STAT_AREA] < max(70, depth.size*.004):
                continue
            interior = cv2.erode(np.uint8(cc == idx), np.ones((3, 3), "uint8"))
            y, x = np.where(interior[::4, ::4])
            x, y = x*4, y*4
            z = depth[y, x]*scale[0]
            keep = np.isfinite(z) & (z > .15) & (z < 15.)
            x, y, z = x[keep], y[keep], z[keep]
            if len(z) < 16:
                continue
            low, high = np.quantile(z, [.05, .95])
            keep = (z >= low) & (z <= high)
            x, y, z = x[keep], y[keep], z[keep]
            rays = np.column_stack((x, y, np.ones(len(x)))) @ inverse.T
            world = (rays*z[:, None]) @ rotation.T + center
            color = np.median(rgb[y, x], axis=0) / 255.
            observed.append(Observation(label, frame, center, world, color))
    return observed, scale


def reconstruct(source):
    """Read registered view arrays and report corroborated visible furniture bounds."""
    source = Path(source)
    spec = json.loads(source.read_text(encoding="utf-8"))
    furniture = {int(code): name for code, name in spec["furniture_labels"].items()}
    landmarks = np.load(source.parent/spec["landmarks_m"], allow_pickle=False)
    observed, calibration = [], {}
    for view in spec["views"]:
        frame = view["frame"]
        if not isinstance(frame, int) or frame in calibration:
            raise ValueError("Each registered frame needs a unique integer ID")
        with np.load(source.parent/view["arrays"], allow_pickle=False) as arrays:
            parts, fit = measure_view(frame, landmarks_m=landmarks, furniture_labels=furniture,
                                      **{name: arrays[name] for name in (
                                          "rgb", "depth", "classes", "camera_matrix", "world_from_camera")})
        observed.extend(parts)
        calibration[frame] = None if fit is None else {
            "depth_scale": fit[0], "held_out_median_relative_error": fit[1]}
    surfaces = []
    for members, points in supported_surfaces(observed):
        group = [observed[i] for i in members]
        low, high = np.quantile(points, [.05, .95], axis=0)
        surfaces.append({"label": group[0].label, "frames": [obs.frame for obs in group],
                         "min_m": low.tolist(), "max_m": high.tolist(),
                         "rgb": np.mean([obs.rgb for obs in group], axis=0).tolist(),
                         "supported_points": len(points)})
    return {"calibration": calibration, "surfaces": surfaces}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="JSON manifest of registered camera arrays")
    args = parser.parse_args()
    print(json.dumps(reconstruct(args.source), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
