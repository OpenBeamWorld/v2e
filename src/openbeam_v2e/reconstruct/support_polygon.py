# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Recover a planar four-sided support from edge fragments in two metric cameras.

Each view supplies a projection matrix and four line segments around the outline
in cyclic order. The two views can start at different sides and wind in either
direction. A held frame from each camera checks the recovered physical polygon.
Coordinates are full-image pixels, metres and world +Z up.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _corners(segments):
    edges = np.asarray(segments, dtype=float)
    if edges.shape != (4, 2, 2) or not np.isfinite(edges).all():
        raise ValueError("Provide four finite pixel segments in cyclic order")
    ends = np.concatenate((edges, np.ones((4, 2, 1))), axis=2)
    lines = np.cross(ends[:, 0], ends[:, 1])
    lengths = np.linalg.norm(lines[:, :2], axis=1)
    if min(lengths) < 5:
        raise ValueError("Each visible edge needs at least five pixels of support")
    lines /= lengths[:, None]
    points = np.cross(lines, np.roll(lines, -1, axis=0))
    if min(abs(points[:, 2])) < .12:
        raise ValueError("Adjacent edge fragments do not resolve a corner")
    xy = points[:, :2] / points[:, 2:]
    # Fragments should lie on the boundary of the inferred face. A trace on
    # another edge's extension must not establish a visible side of this face.
    start = np.roll(xy, 1, axis=0)
    delta = xy - start
    squared = np.sum(delta**2, axis=1)
    if min(squared) < 25:
        raise ValueError("The observed polygon has an unresolved side")
    positions = np.sum((edges - start[:, None]) * delta[:, None], axis=2) / squared[:, None]
    if np.any(positions.max(axis=1) < -.05) or np.any(positions.min(axis=1) > 1.05):
        raise ValueError("Edge fragments lie outside the inferred face")
    cross = delta[:, 0] * np.roll(delta[:, 1], -1) - delta[:, 1] * np.roll(delta[:, 0], -1)
    if not (np.all(cross > 0) or np.all(cross < 0)):
        raise ValueError("The observed support must be a convex face")
    return xy


def _projection(record):
    p = np.asarray(record["projection"], dtype=float)
    if p.shape != (3, 4) or not np.isfinite(p).all() or np.linalg.matrix_rank(p[:, :3]) != 3:
        raise ValueError("Each support view needs a finite nonsingular 3x4 projection")
    return p


def _view(record):
    p = _projection(record)
    if record["frame_id"] == record["held_frame_id"]:
        raise ValueError("Training and held edge fragments require distinct frames")
    return p, _corners(record["edges_px"]), _corners(record["held_edges_px"])


def _order(points, reverse, offset):
    return np.roll(points[::-1] if reverse else points, offset, axis=0)


def _errors(projections, polygon, observations):
    errors = []
    for p, observed in zip(projections, observations):
        projected = polygon @ p[:, :3].T + p[:, 3]
        if np.any(projected[:, 2] <= 0):
            return None
        errors.append(np.linalg.norm(projected[:, :2] / projected[:, 2:] - observed, axis=1))
    return np.array(errors)


def _solve(projections, observed):
    candidates = []
    for reverse in (False, True):
        for offset in range(4):
            aligned = (observed[0], _order(observed[1], reverse, offset))
            points = []
            for pair in zip(*aligned):
                rows = [pixel[i] * p[2] - p[i] for p, pixel in zip(projections, pair) for i in (0, 1)]
                _, _, vt = np.linalg.svd(rows)
                if abs(vt[-1, 3]) < 1e-10:
                    break
                points.append(vt[-1, :3] / vt[-1, 3])
            if len(points) != 4:
                continue
            points = np.array(points)
            centre = points.mean(axis=0)
            _, sizes, vt = np.linalg.svd(points - centre)
            if sizes[1] < .001:
                continue
            n = vt[-1] if vt[-1, 2] >= 0 else -vt[-1]
            normal_offsets = (points - centre) @ n
            polygon = points - normal_offsets[:, None] * n
            turn = np.diff(np.vstack((polygon, polygon[:1])), axis=0)
            signed = np.cross(turn, np.roll(turn, -1, axis=0)) @ n
            if not (np.all(signed > 0) or np.all(signed < 0)):
                continue
            errors = _errors(projections, polygon, aligned)
            if errors is not None:
                candidates.append((float(np.sqrt(np.mean(errors**2))), reverse, offset, polygon, n, errors))
    if not candidates:
        raise ValueError("No convex support projects in front of both cameras")
    return sorted(candidates, key=lambda candidate: candidate[0])


def measure_support_polygon(views):
    """Fit a stationary support and check its held image evidence and stereo baseline."""
    if len(views) != 2 or views[0]["id"] == views[1]["id"]:
        raise ValueError("Two distinct metric cameras are required")
    projections, train, held = zip(*(_view(record) for record in views))
    origins = [-np.linalg.solve(p[:, :3], p[:, 3]) for p in projections]
    if np.linalg.norm(origins[0] - origins[1]) < .0001:
        raise ValueError("The cameras must have a measurable stereo baseline")
    candidates = _solve(projections, train)
    rms, reverse, offset, polygon, normal, train_error = candidates[0]
    # In each view the held annotation follows that view's original edge order.
    held_error = _errors(projections, polygon, (held[0], _order(held[1], reverse, offset)))
    held_candidates = _solve(projections, held)
    independent = held_candidates[0]
    corner_delta = np.linalg.norm(polygon - independent[3], axis=1)
    rays = [polygon - origin for origin in origins]
    ray_lengths = np.linalg.norm(rays[0], axis=1) * np.linalg.norm(rays[1], axis=1)
    cosine = np.sum(rays[0] * rays[1], axis=1) / ray_lengths
    # Near-parallel and near-antiparallel rays are both ill-conditioned.
    parallax = np.rad2deg(np.arccos(np.clip(abs(cosine), 0, 1)))
    runner = candidates[1][0] if len(candidates) > 1 else None
    held_runner = held_candidates[1][0] if len(held_candidates) > 1 else None
    passed = (
        train_error.max() <= 3 and held_error.max() <= 3 and independent[5].max() <= 3
        and corner_delta.max() <= .008 and parallax.min() >= 3 and normal[2] >= np.cos(np.deg2rad(25))
        and independent[1:3] == (reverse, offset)
        and (runner is None or runner - rms >= 3)
        and (held_runner is None or held_runner - independent[0] >= 3)
    )
    return {
        "corners_m": polygon.tolist(), "centre_m": polygon.mean(axis=0).tolist(),
        "up_normal": normal.tolist(), "training_max_px": float(train_error.max()),
        "held_max_px": float(held_error.max()), "independent_max_px": float(independent[5].max()),
        "max_corner_disagreement_m": float(corner_delta.max()), "minimum_parallax_deg": float(parallax.min()),
        "training_rms_px": rms, "next_correspondence_rms_px": runner, "source_checks_passed": bool(passed),
    }


def trace_support_end(gray, edge_px):
    """Follow a marked end of a support in one uint8 grayscale frame.

    Requires the demo-workspace extra. Mark both physical corners even when
    part of the edge is occluded. Returns the fitted segment or None if too
    little of the marked length follows a consistent intensity transition.
    """
    import cv2

    image = np.asarray(gray)
    edge = np.asarray(edge_px, dtype=float)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit grayscale frame")
    if edge.shape != (2, 2) or not np.isfinite(edge).all():
        raise ValueError("Mark both corners of the visible support end")
    if np.any(edge < 0) or np.any(edge > np.array(image.shape[::-1]) - 1):
        raise ValueError("The marked corners must be in the frame")
    vertical = abs(edge[1, 1] - edge[0, 1]) > abs(edge[1, 0] - edge[0, 0])
    if vertical:
        image, edge = image.T, edge[:, ::-1]
    (x0, y0), (x1, y1) = edge[np.argsort(edge[:, 0])]
    x = np.arange(int(np.ceil(x0)) + 7, int(np.floor(x1)) - 7)
    if len(x) < 10:
        return None
    # Search six pixels either side. Exclude corner pixels and never wrap
    # indices around an image boundary or subtract unsigned intensities.
    seed = np.rint(y0 + (y1 - y0) * (x - x0) / (x1 - x0)).astype(int)
    y = seed + np.arange(-6, 7)[:, None]
    if y.min() < 1 or y.max() >= len(image) - 1:
        return None
    strength = abs(image[y + 1, x].astype(float) - image[y - 1, x])
    samples = y[strength.argmax(axis=0), np.arange(len(x))]
    keep = strength.max(axis=0) >= 32
    if keep.mean() < .35:
        return None
    points = np.column_stack((x[keep], samples[keep])).astype(np.float32)
    vx, vy, u, v = cv2.fitLine(points, cv2.DIST_HUBER, 0, .0001, .0001).ravel().astype(float)
    if abs(vx) < 1e-6:
        return None
    errors = abs(v + vy / vx * (x - u) - samples)
    inliers = keep & (errors < 2)
    if inliers.mean() < .35 or np.ptp(x[inliers]) < .5 * len(x):
        return None
    line = np.column_stack((edge[:, 0], v + vy / vx * (edge[:, 0] - u)))
    if np.any(line[:, 1] < 0) or np.any(line[:, 1] >= len(image)):
        return None
    return {"edge_px": (line[:, ::-1] if vertical else line).tolist(),
            "fraction": float(inliers.mean()), "mean_error_px": float(errors[inliers].mean())}


def estimate_support_span(views, *, xy_bounds_m, plane_z_m, axis, plane_error_m=.02, edge_error_px=2.):
    """Bound the length of a horizontal rectangular support when each camera sees one end.

    Supply its prior [[xmin, ymin], [xmax, ymax]], top height and length axis
    (0 for X, 1 for Y). Each view supplies id, metric projection and frames.
    Each frame supplies frame_id and the two corners of that end in edge_px,
    for example from trace_support_end. Use independent times and confirm
    visually that the views show opposite ends of the same surface.

    The prior plane and width are assumptions. Only extend the length where
    all repeats still support it under the given plane and image shifts.
    Image shifts follow the scan direction perpendicular to the dominant
    pixel axis. These sensitivity bounds exclude camera calibration error.
    Inconsistent observations leave the original bounds unchanged.
    """
    from .geom import intersect_plane

    bounds = np.array(xy_bounds_m, dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise ValueError("Expected finite ordered XY bounds in metres")
    if type(axis) is not int or axis not in (0, 1):
        raise ValueError("Length axis must be 0 or 1")
    if not np.isfinite([plane_z_m, plane_error_m, edge_error_px]).all() or min(plane_error_m, edge_error_px) < 0:
        raise ValueError("Expected finite height and nonnegative perturbations")
    if len(views) != 2 or views[0]["id"] == views[1]["id"]:
        raise ValueError("Two distinct metric cameras are required")
    across = 1 - axis
    width = bounds[1, across] - bounds[0, across]
    ends, origins = [], []
    passed = True
    for view in views:
        p = _projection(view)
        inv = np.linalg.inv(p[:, :3])
        origin = -inv @ p[:, 3]
        origins.append(origin)
        frames = view["frames"]
        if len(frames) < 2 or len({f["frame_id"] for f in frames}) != len(frames):
            raise ValueError("Each end requires at least two distinct frames")
        xy = np.array([f["edge_px"] for f in frames], dtype=float)
        if xy.shape != (len(frames), 2, 2) or not np.isfinite(xy).all():
            raise ValueError("Expected a finite pair of corners per frame")
        dominant = np.argmax(abs(xy[0, 1] - xy[0, 0]))
        reverse = xy[:, 0, dominant] > xy[:, 1, dominant]
        xy[reverse] = xy[reverse, ::-1]
        if np.any(np.ptp(xy[:, :, dominant], axis=1) < 5):
            raise ValueError("Each end needs five pixels of support")
        spread = float(np.ptp(xy, axis=0).max())
        extent = []
        for shift in (0., -edge_error_px, edge_error_px):
            pixels = np.ones((*xy.shape[:2], 3))
            pixels[:, :, :2] = xy
            pixels[:, :, 1 - dominant] += shift
            rays = pixels @ inv.T
            for dz in (0., -plane_error_m, plane_error_m):
                xyz, _ = intersect_plane(origin, rays, offset=plane_z_m + dz)
                if not np.isfinite(xyz).all():
                    raise ValueError("An end ray misses the support plane")
                if not extent:
                    nominal = xyz
                extent.append(xyz[:, :, axis])
        cross = np.sort(nominal[:, :, across], axis=1)
        aligned = abs(cross - bounds[:, across]).max() <= .22 * width
        width_ok = abs(np.ptp(cross, axis=1) / width - 1).max() < .22
        skew_ok = np.ptp(extent[0], axis=1).max() <= .3 * width
        valid = bool(spread <= 3 and aligned and width_ok and skew_ok)
        passed &= valid
        ends.append({"id": view["id"], "valid": valid, "spread_px": spread,
                     "nominal_m": float(np.median(extent[0])),
                     "min_m": float(np.min(extent)), "max_m": float(np.max(extent))})
    if np.linalg.norm(origins[0] - origins[1]) < .0001:
        raise ValueError("The cameras must have a measurable baseline")
    lo, hi = sorted(ends, key=lambda e: e["nominal_m"])
    passed &= bool(lo["max_m"] < bounds[:, axis].mean() < hi["min_m"])
    if passed:
        bounds[0, axis] = min(bounds[0, axis], lo["max_m"])
        bounds[1, axis] = max(bounds[1, axis], hi["min_m"])
    return {"source_checks_passed": passed, "xy_bounds_m": bounds.tolist(), "ends": ends}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path, help="JSON array of two calibrated views")
    args = parser.parse_args()
    print(json.dumps(measure_support_polygon(json.loads(args.observations.read_text())), indent=2))


if __name__ == "__main__":
    main()
