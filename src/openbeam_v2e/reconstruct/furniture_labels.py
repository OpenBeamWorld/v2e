# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Match source-observed furniture names to unclassified metric room regions.

Regions and hypotheses supply axis-aligned min_m/max_m coordinates in the same
metric frame. Each hypothesis also supplies a label, triangulated points_xyz_m
corroborated in multiple source images, and view_centers_m for those images.
The returned assignments refer to the original IDs. The caller retains all
unassigned regions. The default thresholds apply to indoor furniture.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _box(record):
    corners = np.asarray([record["min_m"], record["max_m"]], dtype=float)
    if corners.shape != (2, 3) or not np.isfinite(corners).all() or np.any(corners[1] <= corners[0]):
        raise ValueError("min_m and max_m must define a finite box with positive side lengths")
    return corners


def _locations(record, field):
    values = np.asarray(record[field], dtype=float)
    if values.size == 0:
        return np.empty((0, 3))
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError(f"{field} must contain finite XYZ coordinates")
    return values


def assign_furniture_labels(regions, hypotheses, *, generic_label="unclassified floor-supported furniture"):
    """Return mutually unambiguous region–hypothesis assignments from source geometry."""
    regions_by_id = {r["id"]: r for r in regions}
    if len(regions_by_id) != len(regions):
        raise ValueError("region IDs must be unique")
    generic = {key: _box(r) for key, r in regions_by_id.items() if r["label"] == generic_label}
    options = []
    for index, hypothesis in enumerate(hypotheses):
        label = hypothesis["label"]
        if not isinstance(label, str) or not label.strip() or label == generic_label:
            raise ValueError("a hypothesis must have an observed class label")
        lo, hi = _box(hypothesis)
        points = _locations(hypothesis, "points_xyz_m")
        cameras = _locations(hypothesis, "view_centers_m")
        if len(np.unique(points, axis=0)) < 8 or len(cameras) < 2:
            continue
        if max(np.linalg.norm(cameras - center, axis=1).max() for center in cameras) < .18:
            continue
        for region, (old_lo, old_hi) in generic.items():
            ratio = (hi - lo) / (old_hi - old_lo)
            if np.any((ratio < .35) | (ratio > 2.8)):
                continue
            overlap = float(np.prod(np.maximum(0., np.minimum(hi, old_hi) - np.maximum(lo, old_lo))))
            volumes = (np.prod(hi - lo), np.prod(old_hi - old_lo))
            iou = float(overlap / (sum(volumes) - overlap))
            coverage = float(overlap / min(volumes))
            inside = np.all((points >= old_lo - .12) & (points <= old_hi + .12), axis=1)
            fraction = float(np.mean(inside))
            if iou >= .15 and coverage >= .35 and fraction >= .40:
                options.append({
                    "region": region, "candidate": index, "label": label,
                    "weight": (iou + coverage + fraction) / 3., "iou": iou,
                    "volume_intersection_ratio": coverage, "point_fraction": fraction,
                })
    accepted = []
    for pair in options:
        rivals = (p["weight"] for p in options if p is not pair and
                  (p["region"] == pair["region"] or p["candidate"] == pair["candidate"]))
        if pair["weight"] - max(rivals, default=0.) >= .12:
            accepted.append(pair)
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="JSON document containing regions and hypotheses")
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding="utf-8"))
    print(json.dumps(assign_furniture_labels(source["regions"], source["hypotheses"]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
