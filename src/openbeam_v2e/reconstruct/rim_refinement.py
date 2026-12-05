# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Refine the world-space opening of an initially empty, stationary round receiver."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from .round_vessel import _vector, _video_frames

_ANGLES = np.arange(96) * 2 * np.pi / 96
_COS, _SIN = np.cos(_ANGLES), np.sin(_ANGLES)
_TRAINING_SECTORS = (np.arange(96) // 8) % 2 == 0
# Two disjoint fits, then four additional observations of the still-empty receiver.
_CAPTURE_TIMES = (0.035, 0.115, 0.015, 0.060, 0.085, 0.100)


def _edge_image(frame):
    import cv2

    gray = cv2.GaussianBlur(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0.7
    ).astype(np.float32)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    return gray, dx, dy


def _lip_score(view, rings, frame, sectors):
    """Score a narrow circular lip projected into the observation, allowing a bright or dark ridge."""
    rings = np.atleast_2d(rings)
    world = np.stack(
        (
            rings[:, 0, None] + rings[:, 3, None] * _COS,
            rings[:, 1, None] + rings[:, 3, None] * _SIN,
            np.repeat(rings[:, 2, None], len(_ANGLES), axis=1),
        ),
        axis=2,
    )
    projection = view["projection"]
    camera = world @ projection[:, :3].T + projection[:, 3]
    uv = camera[:, :, :2] / np.maximum(camera[:, :, 2, None], 1e-8)
    tangent = np.roll(uv, -1, axis=1) - np.roll(uv, 1, axis=1)
    normal = np.stack((-tangent[:, :, 1], tangent[:, :, 0]), axis=2)
    normal /= np.maximum(np.linalg.norm(tangent, axis=2, keepdims=True), 1e-8)
    gray, dx, dy = view["frames"][frame]
    height, width = gray.shape
    visible = (
        (camera[:, :, 2] > 0)
        & (uv[:, :, 0] >= 5)
        & (uv[:, :, 0] < width - 6)
        & (uv[:, :, 1] >= 5)
        & (uv[:, :, 1] < height - 6)
    )

    def sample(image, offset):
        point = uv + offset * normal
        x = np.clip(np.rint(point[:, :, 0]), 0, width - 1).astype(int)
        y = np.clip(np.rint(point[:, :, 1]), 0, height - 1).astype(int)
        return image[y, x]

    center = sample(gray, 0)
    left, right = sample(gray, -3), sample(gray, 3)
    ridge = np.maximum(
        np.minimum(center - left, center - right),
        np.minimum(left - center, right - center),
    )
    edge = np.maximum.reduce(
        [
            np.abs(
                sample(dx, offset) * normal[:, :, 0]
                + sample(dy, offset) * normal[:, :, 1]
            )
            for offset in (-1.6, 0, 1.6)
        ]
    )
    contrast = 0.62 * np.clip((ridge + 1) / 18, 0, 1) + 0.38 * np.clip(edge / 24, 0, 1)
    mask = visible & sectors
    count = mask.sum(axis=1)
    score = (contrast * mask).sum(axis=1) / np.maximum(count, 1)
    return np.where(count >= sectors.sum() * 0.53, score, 0.0)


def _fit(views, seed, support_z, frame, sectors):
    """Search a bounded neighbourhood, refining multiple spatially distinct circle proposals."""
    centers = [seed]
    steps = (
        (0.030, 0.030, 0.025, 0.019),
        (0.010, 0.010, 0.009, 0.007),
        (0.0032, 0.0032, 0.0032, 0.0025),
    )
    for level, radius in enumerate(steps):
        offsets = np.array(
            list(
                itertools.product(
                    *[np.linspace(-r, r, 5 if level < 2 else 3) for r in radius]
                )
            )
        )
        rings = np.unique(
            np.round(np.vstack([center + offsets for center in centers]), 6), axis=0
        )
        delta = rings - seed
        admissible = (
            (np.linalg.norm(delta[:, :2], axis=1) <= 0.041)
            & (abs(delta[:, 2]) <= 0.036)
            & (abs(delta[:, 3]) <= 0.026)
            & (rings[:, 3] >= 0.020)
            & (rings[:, 3] <= 0.15)
            & (rings[:, 2] >= support_z + 0.018)
            & (rings[:, 2] <= support_z + 0.23)
        )
        rings = rings[admissible]
        if not len(rings):
            return None
        scores = []
        for start in range(0, len(rings), 144):
            batch = rings[start : start + 144]
            a, b = [_lip_score(v, batch, frame, sectors) for v in views]
            scores.extend(0.55 * np.minimum(a, b) + 0.45 * np.mean((a, b), axis=0))
        if not np.any(scores):
            return None
        centers = []
        for idx in np.argsort(scores)[::-1]:
            if all(
                np.linalg.norm((rings[idx] - old) / radius) > 0.68 for old in centers
            ):
                centers.append(rings[idx])
            if len(centers) == 3:
                break
    return centers[0]


def _held_images(view, prior, candidate):
    original_frames = set(view["indices"][:2])
    observations = []
    for frame, index in enumerate(view["indices"][2:], start=2):
        if index in original_frames:
            continue
        original_frames.add(index)
        original, proposed = _lip_score(
            view, [prior, candidate], frame, ~_TRAINING_SECTORS
        )
        observations.append(
            {"frame": index, "original": float(original), "candidate": float(proposed)}
        )
    if len(observations) < 2:
        return {
            "camera": view["camera"],
            "passed": False,
            "observations": observations,
            "reason": "insufficient independent frames",
        }
    original = np.array([r["original"] for r in observations])
    proposed = np.array([r["candidate"] for r in observations])
    gain = proposed - original
    repeatability = max(
        0.018,
        np.median(abs(proposed - np.median(proposed)))
        + np.median(abs(original - np.median(original))),
    )
    return {
        "camera": view["camera"],
        "observations": observations,
        "median_gain": float(np.median(gain)),
        "temporal_uncertainty": float(repeatability),
        "passed": bool(np.all(gain > 0) and np.median(gain) > repeatability),
    }


def refine_round_rim(
    inputs, *, center_xy_m, support_z_m, base_radius_m, rim_radius_m, height_m
):
    """Refine a source-derived shell using two calibrated videos of a stationary, initially empty receiver.

    All distances are metres in the common camera world with +Z up. Supply the geometry
    returned by measure_round_vessel. Each independent fit uses different initial times and
    circumferential sectors. Additional early frames compare the first proposal with the
    input geometry, with both cameras voting independently. Accepted geometry can be passed
    directly to add_round_shell and check_round_shell. The supporting plane and base radius
    retain their measured values.
    """
    xy = _vector(center_xy_m, 2, "center_xy_m")
    dimensions = np.asarray([base_radius_m, rim_radius_m, height_m], dtype=float)
    if (
        dimensions.shape != (3,)
        or not np.isfinite(dimensions).all()
        or min(dimensions) <= 0
        or not np.isfinite(support_z_m)
    ):
        raise ValueError(
            "Positive finite vessel dimensions and a finite support height are required"
        )
    seed = np.r_[xy, support_z_m + height_m, rim_radius_m]
    views = []
    for name, projection, origin, _, indices, frames in _video_frames(
        Path(inputs), _CAPTURE_TIMES, require_distinct=False
    ):
        views.append(
            {
                "camera": name,
                "projection": projection,
                "origin": origin,
                "indices": indices,
                "frames": [_edge_image(im) for im in frames],
            }
        )
    if np.linalg.norm(views[0]["origin"] - views[1]["origin"]) < 1e-5:
        raise ValueError("Rim refinement requires two distinct camera locations")
    result = {"accepted": False, "frames": {v["camera"]: v["indices"] for v in views}}
    if any(v["indices"][0] == v["indices"][1] for v in views):
        return {**result, "reason": "insufficient independent fitting times"}
    first = _fit(views, seed, support_z_m, 0, _TRAINING_SECTORS)
    held = _fit(views, seed, support_z_m, 1, ~_TRAINING_SECTORS)
    if first is None or held is None:
        return {**result, "reason": "no supported optical rim in both views"}
    result.update(first_ring_m=first.tolist(), held_ring_m=held.tolist())
    repeated = (
        np.linalg.norm(first[:2] - held[:2]) <= 0.018
        and abs(first[2] - held[2]) <= 0.015
        and abs(first[3] - held[3]) <= 0.012
    )
    if not repeated:
        return {**result, "reason": "independent rim fits disagree"}
    images = [_held_images(v, seed, first) for v in views]
    result["held_views"] = images
    if not all(v["passed"] for v in images):
        return {
            **result,
            "reason": "held images did not consistently improve beyond repeat uncertainty",
        }
    if not 0.36 < base_radius_m / first[3] < 1.2:
        return {
            **result,
            "reason": "refined opening is inconsistent with the measured base",
        }
    result.update(
        accepted=True,
        geometry={
            "center_xy_m": first[:2].tolist(),
            "support_z_m": float(support_z_m),
            "base_radius_m": float(base_radius_m),
            "rim_radius_m": float(first[3]),
            "height_m": float(first[2] - support_z_m),
        },
    )
    return result
