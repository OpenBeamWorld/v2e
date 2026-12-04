# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Locate furniture using depth maps and registered metric walkthrough cameras."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Observation:
    """A visible surface component in the registered room frame (metres)."""

    label: str
    frame: int
    camera: np.ndarray
    points: np.ndarray
    rgb: np.ndarray


def calibrate_depth(prediction, uv, camera_z):
    """Fit a depth scale on visible landmarks and verify it on separate image tiles."""
    depth = np.asarray(prediction, dtype=float)
    uv = np.asarray(uv, dtype=float)
    z = np.asarray(camera_z, dtype=float)
    if depth.ndim != 2 or uv.shape != (len(z), 2) or z.ndim != 1:
        raise ValueError("Expected an HxW depth map and matching 2D pixels and camera depths")
    h, w = depth.shape
    within = (np.isfinite(z) & (z > .12) & np.isfinite(uv).all(axis=1)
              & (uv[:, 0] >= 0) & (uv[:, 0] <= w-1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h-1))
    x, y = np.rint(uv[within]).astype(int).T
    z = z[within]
    # One nearest landmark per tile reduces occlusion and repetitive feature bias.
    tiles = y // 6 * ((w+5)//6) + x // 6
    order = np.argsort(z, kind="stable")
    _, unique = np.unique(tiles[order], return_index=True)
    keep = order[unique]
    x, y, z = x[keep], y[keep], z[keep]
    measured = depth[y, x]
    valid = np.isfinite(measured) & (measured > .05)
    holdout = (x // 24 + 2*(y // 24)) % 3 == 0
    train, test = valid & ~holdout, valid & holdout
    if train.sum() < 18 or test.sum() < 8:
        return None
    scale = float(np.median(z[train] / measured[train]))
    error = np.abs(measured[test] * scale / z[test] - 1)
    if not .15 < scale < 7 or np.median(error) > .18 or np.mean(error < .28) < .70:
        return None
    return scale, float(np.median(error))


def supported_surfaces(observations):
    """Return same-class surface samples corroborated by a second displaced camera.

    Distances are in metres. One-to-one matching per pair of frames excludes
    ambiguous proposals when several pieces of furniture share a class.
    Every returned point has nearby support in a different view.
    """
    trees = []
    for obs in observations:
        points = np.asarray(obs.points)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Each point cloud must contain finite XYZ coordinates")
        if np.shape(obs.camera) != (3,) or not np.isfinite(obs.camera).all():
            raise ValueError("Each camera center must contain three finite coordinates")
        trees.append(cKDTree(points))
    pairs = []
    for j, b in enumerate(observations):
        for i, a in enumerate(observations[:j]):
            if a.label != b.label or a.frame == b.frame or np.linalg.norm(a.camera-b.camera) < .18:
                continue
            if min(len(a.points), len(b.points)) < 16:
                continue
            if np.any(a.points.min(0) > b.points.max(0)+.16) or np.any(b.points.min(0) > a.points.max(0)+.16):
                continue
            ia = trees[j].query(a.points, distance_upper_bound=.14)[0] < .14
            ib = trees[i].query(b.points, distance_upper_bound=.14)[0] < .14
            agreement = min(ia.mean(), ib.mean())
            if agreement >= .23 and min(ia.sum(), ib.sum()) >= 12:
                pairs.append((float(agreement), i, j, ia, ib))
    groups = [{i} for i in range(len(observations))]
    masks = [np.zeros(len(obs.points), dtype=bool) for obs in observations]
    for _, i, j, left, right in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
        group = groups[i]
        if j not in group:
            other = groups[j]
            if {observations[k].frame for k in group} & {observations[k].frame for k in other}:
                continue
            group = group | other
            for k in group:
                groups[k] = group
        masks[i] |= left
        masks[j] |= right
    result = []
    for i, group in enumerate(groups):
        if i != min(group) or len(group) < 2:
            continue
        ids = sorted(group)
        points = np.concatenate([observations[k].points[masks[k]] for k in ids])
        result.append((ids, points))
    return result
