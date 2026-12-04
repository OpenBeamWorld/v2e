# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Exercise independent depth calibration, duplicate views and nearby objects."""
from itertools import product

import numpy as np
import pytest

from openbeam_v2e.reconstruct.room_depth import Observation, calibrate_depth, supported_surfaces


def calibration_fixture():
    y, x = np.mgrid[:96, :144]
    depth = 1 + .005 * x + .008 * y
    v, u = y[3::8, 3::8].ravel(), x[3::8, 3::8].ravel()
    return depth, np.column_stack((u, v)), 1.7 * depth[v, u]


def test_recovers_known_scale_with_occluded_landmarks():
    depth, uv, z = calibration_fixture()
    fit = calibrate_depth(depth, np.tile(uv, (2, 1)), np.r_[3*z, z])
    assert fit == pytest.approx((1.7, 0), abs=1e-9)


def test_rejects_depth_that_only_agrees_in_training_tiles():
    depth, uv, z = calibration_fixture()
    held = (uv[:, 0] // 24 + 2 * (uv[:, 1] // 24)) % 3 == 0
    z[held] *= 2
    assert calibrate_depth(depth, uv, z) is None
    assert calibrate_depth(depth, uv[:8], z[:8]) is None


def sample(frame, camera_x, x=0, label="chair"):
    p = np.array(list(product(np.linspace(0, .4, 6), repeat=2)))
    pts = np.column_stack((p[:, 0] + x, p[:, 1], np.full(len(p), .5)))
    return Observation(label, frame, np.array([camera_x, -1., .8]), pts, np.ones(3))


def test_metric_support_stays_with_each_observed_object():
    obs = [sample(0, 0), sample(1, .4, .025), sample(0, 0, 1.6), sample(1, .4, 1.64)]
    groups = supported_surfaces(obs)
    assert [ids for ids, _ in groups] == [[0, 1], [2, 3]]
    assert all(len(points) == 72 for _, points in groups)


@pytest.mark.parametrize("other", [
    sample(0, .3), sample(1, .05), sample(1, .3, label="cabinet"), sample(1, .3, 2.)
])
def test_unconfirmed_observation_adds_no_furniture(other):
    assert supported_surfaces([sample(0, 0), other]) == []


def test_nonfinite_coordinates_are_rejected():
    bad = sample(1, .45)
    bad.points[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite XYZ"):
        supported_surfaces([sample(0, 0), bad])


def test_depth_from_a_cropped_camera_grid_uses_only_observed_pixels():
    pytest.importorskip("cv2")
    from openbeam_v2e.reconstruct.room_furniture import _depth_on_rgb_grid

    k = np.array([[100, 0, 10], [0, 100, 8], [0, 0, 1.]])
    crop = np.array([[.5, 0, -1], [0, .5, -2], [0, 0, 1.]])
    y, x = np.mgrid[:7, :8]
    depth = (1 + .1*x + .2*y).astype(float)
    depth[3, 3] = np.nan
    aligned = _depth_on_rgb_grid(depth, crop @ k, k, (20, 24))
    assert aligned[6, 5] == pytest.approx(1 + .1*1.5 + .2*1)
    assert np.isnan(aligned[9, 7])  # Bilinear footprint touches the missing sample.
    assert np.isnan(aligned[2, 3]) and np.isnan(aligned[11, 1])
    assert aligned[4, 2] == depth[0, 0]
    with pytest.raises(ValueError, match="camera matrix"):
        _depth_on_rgb_grid(depth, np.zeros((3, 3)), k, (20, 24))


def test_separate_depth_grid_requires_its_actual_intrinsics():
    pytest.importorskip("cv2")
    from openbeam_v2e.reconstruct.room_furniture import measure_view

    with pytest.raises(ValueError, match="requires depth_camera_matrix"):
        measure_view(0, rgb=np.zeros((96, 144, 3), np.uint8), classes=np.zeros((96, 144), np.uint8),
                     depth=np.ones((48, 72)), camera_matrix=np.eye(3), world_from_camera=np.eye(4),
                     landmarks_m=np.empty((0, 3)), furniture_labels={})


@pytest.mark.parametrize("processed_grid", [False, True])
def test_registered_camera_files_locate_real_surface_in_metres(tmp_path, processed_grid):
    import json

    pytest.importorskip("cv2")
    from openbeam_v2e.reconstruct.room_furniture import reconstruct

    # Two cameras observe the same colored rectangle on the z=2 metre plane.
    h, w = 96, 144
    k = np.array([[100, 0, 72], [0, 100, 48], [0, 0, 1.]])
    y, x = np.mgrid[:h, :w]
    landmarks = np.column_stack(((x[::6, ::6].ravel()-72)*.02,
                                 (y[::6, ::6].ravel()-48)*.02,
                                 np.full(x[::6, ::6].size, 2.)))
    np.save(tmp_path/"landmarks.npy", landmarks)
    manifest = {"landmarks_m": "landmarks.npy", "furniture_labels": {"1": "cabinet"}, "views": []}
    for frame, offset in enumerate((0., .24)):
        pose = np.eye(4)
        pose[0, 3] = offset
        label = (abs((x-72)*.02 + offset) < .45) & (abs((y-48)*.02) < .35)
        pixels = np.zeros((h, w, 3), dtype=np.uint8)
        pixels[label] = [128, 64, 0]
        file = f"frame{frame}.npz"
        options = {}
        shape = (h, w)
        if processed_grid:
            options["depth_camera_matrix"] = np.array([[.5, 0, -2], [0, .5, -3], [0, 0, 1]]) @ k
            shape = (h//2-6, w//2-4)
        np.savez(tmp_path/file, rgb=pixels, depth=np.ones(shape), classes=np.uint8(label),
                 camera_matrix=k, world_from_camera=pose, **options)
        manifest["views"].append({"frame": frame, "arrays": file})
    spec = tmp_path/"views.json"
    spec.write_text(json.dumps(manifest))
    report = reconstruct(spec)
    assert [v["depth_scale"] for v in report["calibration"].values()] == pytest.approx([2, 2])
    assert len(report["surfaces"]) == 1
    observed = report["surfaces"][0]
    assert observed["label"] == "cabinet" and observed["frames"] == [0, 1]
    assert observed["min_m"] == pytest.approx([-.4, -.32, 2], abs=.13)
    assert observed["max_m"] == pytest.approx([.4, .32, 2], abs=.13)
    assert observed["rgb"] == pytest.approx([128/255, 64/255, 0])
