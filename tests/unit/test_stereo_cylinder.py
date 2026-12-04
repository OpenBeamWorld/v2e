# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys

import numpy as np
import pytest

from openbeam_v2e.reconstruct.stereo_cylinder import measure_stereo_cylinder


def photographed(axis=(0.15, -0.06, 0.987), shift=(0., 0., 0.)):
    cv2 = pytest.importorskip("cv2")
    centre = np.array([0.46, -0.09, 0.085])
    length, radius = 0.123, 0.014
    axis = np.array(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    tangent = np.cross(axis, [0, 1, 0])
    tangent /= np.linalg.norm(tangent)
    angles = np.linspace(0, 2 * np.pi, 91)
    ring = radius * (np.cos(angles)[:, None] * tangent + np.sin(angles)[:, None] * np.cross(axis, tangent))
    vertices = np.vstack((centre - axis * length / 2 + ring, centre + axis * length / 2 + ring))
    records = []
    for index, eye in enumerate((np.array([0.12, -0.58, 0.34]), np.array([0.91, 0.28, 0.46]))):
        forward = (centre - eye) / np.linalg.norm(centre - eye)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        rotation = np.vstack((right, np.cross(forward, right), forward))
        k = np.array([[560, 0, 148], [0, 560, 133], [0, 0, 1]])
        projection = k @ np.column_stack((rotation, -rotation @ eye))
        masks = []
        for delta in (np.zeros(3), np.asarray(shift)):
            image_points = (vertices + delta) @ projection[:, :3].T + projection[:, 3]
            uv = image_points[:, :2] / image_points[:, 2:]
            mask = np.zeros((266, 296), np.uint8)
            cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 1)
            masks.append(mask)
        records.append(dict(id=str(index), projection=projection, mask=masks[0], held_mask=masks[1],
                            frame_id=4, held_frame_id=11))
    return records, centre, axis, length, radius


@pytest.mark.parametrize("direction", [(0.15, -0.06, 0.987), (-0.79, 0.60, 0.12)])
def test_measures_unconstrained_cylinder_and_lowest_surface(direction):
    views, centre, axis, length, radius = photographed(direction)
    result = measure_stereo_cylinder(views)
    assert result["source_checks_passed"]
    assert np.linalg.norm(result["centre_m"] - centre) < 0.002
    assert abs(np.dot(axis, result["axis"])) > np.cos(np.deg2rad(2))
    assert result["length_m"] == pytest.approx(length, abs=0.003)
    assert result["radius_m"] == pytest.approx(radius, abs=0.002)
    bottom = centre[2] - abs(axis[2]) * length / 2 - radius * np.sqrt(1 - axis[2] ** 2)
    assert result["lowest_surface_z_m"] == pytest.approx(bottom, abs=0.002)
    assert min(view["held_iou"] for view in result["views"]) > 0.95


def test_held_object_motion_cannot_confirm_a_stationary_pose():
    views, *_ = photographed(shift=(0.032, -0.021, 0.02))
    result = measure_stereo_cylinder(views)
    assert not result["source_checks_passed"]
    assert result["independent_centre_difference_m"] > 0.036
    assert min(view["independent_fit_iou"] for view in result["views"]) > 0.95


def test_requires_independent_frames_and_well_conditioned_cameras():
    views, *_ = photographed()
    views[0]["held_frame_id"] = views[0]["frame_id"]
    with pytest.raises(ValueError, match="distinct source frames"):
        measure_stereo_cylinder(views)
    views[0]["held_frame_id"] = 20
    views[1] = {**views[0], "id": "other"}
    with pytest.raises(ValueError, match="triangulated|coincides|separate"):
        measure_stereo_cylinder(views)
    views[0]["mask"] = np.ones((15, 20))
    with pytest.raises(ValueError, match="boundary"):
        measure_stereo_cylinder(views)


def test_npz_command_emits_the_same_source_measurement(tmp_path):
    views, *_ = photographed()
    sources = []
    for view in views:
        path = tmp_path / (view["id"] + ".npz")
        np.savez(path, **{name: data for name, data in view.items() if name != "id"})
        sources.append(str(path))
    completed = subprocess.run([sys.executable, "-m", "openbeam_v2e.reconstruct.stereo_cylinder", *sources],
                               check=True, text=True, capture_output=True)
    result = json.loads(completed.stdout)
    assert result["source_checks_passed"]
    assert [row["id"] for row in result["views"]] == sources
