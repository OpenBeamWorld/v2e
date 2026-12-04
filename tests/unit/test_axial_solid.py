# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Dimension fitting and independent-view rejection for rotational solids."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from openbeam_v2e.reconstruct.axial_solid import fit_axial_solid


def photographed(kind):
    radii = {
        "ellipsoid": np.sin(np.linspace(0, np.pi, 41)) * 1.8,
        "cylinder": [1.8, 1.8],
        "bottle": [1.5, 1.8, 1.65, 1.05, 0.75, 0.7],
    }[kind]
    heights = {
        "ellipsoid": 1.6 * (1 - np.cos(np.linspace(0, np.pi, 41))),
        "cylinder": [0, 3.2],
        "bottle": np.array([0, 0.14, 0.57, 0.79, 0.95, 1.0]) * 3.2,
    }[kind]
    theta = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    points = np.concatenate(
        [
            np.column_stack(
                [r * np.cos(theta), r * np.sin(theta), np.full(len(theta), z)]
            )
            for r, z in zip(radii, heights)
        ]
    )
    result = []
    for i, eye in enumerate(([5, -8, 5], [-5, -7, 7], [1, -1.5, 10])):
        eye = np.array(eye)
        forward = np.array([0.0, 0.0, 1.7]) - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        rot = np.array([right, np.cross(forward, right), forward])
        k = np.array([[310.0, 0.0, 180.0], [0.0, 310.0, 150.0], [0.0, 0.0, 1.0]])
        camera = k @ np.column_stack((rot, -rot @ eye))
        translated = points + [0.3 * i, -0.4, 0]
        homogeneous = translated @ camera[:, :3].T + camera[:, 3]
        uv = homogeneous[:, :2] / homogeneous[:, 2:]
        mask = np.zeros((300, 360), np.uint8)
        cv2.fillConvexPoly(
            mask, np.rint(cv2.convexHull(uv.astype(np.float32))).astype(np.int32), 1
        )
        result.append(dict(id=str(i), projection=camera, mask=mask))
    return result


@pytest.mark.parametrize("kind", ["cylinder", "ellipsoid", "bottle"])
def test_recovers_metric_dimensions_and_checks_held_out_silhouette(kind):
    result = fit_axial_solid(kind, photographed(kind), 0.018)
    assert result["source_checks_passed"]
    assert result["height_m"] == pytest.approx(0.018 * 3.2, abs=0.001)
    assert result["max_radius_m"] == pytest.approx(0.018 * 1.8, abs=0.001)
    assert [v["id"] for v in result["views"] if v["held_out"]] == ["2"]


def test_independent_shape_disagreement_leaves_training_dimensions_intact():
    views = photographed("cylinder")
    expected = fit_axial_solid("cylinder", views, 0.018)
    mask = views[2]["mask"]
    views[2]["mask"] = cv2.dilate(mask, np.ones((31, 31), np.uint8))
    measured = fit_axial_solid("cylinder", views, 0.018)
    assert not measured["source_checks_passed"]
    assert measured["height_m"] == pytest.approx(expected["height_m"])
    assert measured["max_radius_m"] == pytest.approx(expected["max_radius_m"])


def test_requires_two_named_cameras_with_foreground():
    views = photographed("ellipsoid")
    with pytest.raises(ValueError, match="two uniquely"):
        fit_axial_solid("ellipsoid", [views[0], views[0]], 0.018)
    views[1]["mask"][:] = 0
    with pytest.raises(ValueError, match="No foreground"):
        fit_axial_solid("ellipsoid", views, 0.018)
