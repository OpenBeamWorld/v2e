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


def _view(record):
    p = np.asarray(record["projection"], dtype=float)
    if p.shape != (3, 4) or not np.isfinite(p).all() or np.linalg.matrix_rank(p[:, :3]) != 3:
        raise ValueError("Each support view needs a finite nonsingular 3x4 projection")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path, help="JSON array of two calibrated views")
    args = parser.parse_args()
    print(json.dumps(measure_support_polygon(json.loads(args.observations.read_text())), indent=2))


if __name__ == "__main__":
    main()
