# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import copy

import numpy as np
import pytest

from openbeam_v2e.reconstruct.support_polygon import measure_support_polygon


def scene():
    xyz = np.array([[.13, -.21, .09], [.45, -.18, .10], [.42, .11, .118], [.10, .14, .111]])
    # Make the real support planar and slightly tilted. Its outline is a trapezoid.
    xyz[:, 2] = .08 + .03 * xyz[:, 0] + .05 * xyz[:, 1]
    views = []
    for i, origin in enumerate([[-.5, -.2, .6], [.9, -.7, .5]]):
        z = xyz.mean(axis=0) - origin
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1])
        x /= np.linalg.norm(x)
        rotation = np.array([x, np.cross(z, x), z])
        p = np.array([[600, 0, 300], [0, 605, 225], [0, 0, 1]]) @ rotation @ np.column_stack((np.eye(3), -np.array(origin)))
        image = xyz @ p[:, :3].T + p[:, 3]
        corners = image[:, :2] / image[:, 2:]
        if i:
            corners = np.roll(corners[::-1], 2, axis=0)
        ends = np.roll(corners, -1, axis=0)
        # Both views can supply short fragments away from the physical corners.
        edges = np.stack((.78 * corners + .22 * ends, .28 * corners + .72 * ends), axis=1)
        views.append(dict(id=f"camera{i}", projection=p, frame_id=0, held_frame_id=10,
                          edges_px=edges.copy(), held_edges_px=edges.copy()))
    return xyz, views


def test_partial_fragments_recover_trapezoid_with_reversed_camera_winding():
    truth, views = scene()
    recovered = measure_support_polygon(views)
    assert recovered["source_checks_passed"]
    np.testing.assert_allclose(recovered["corners_m"], np.roll(truth, -1, axis=0), atol=1e-8)
    assert recovered["held_max_px"] < 1e-7


def test_independent_frame_rejects_shift_and_does_not_change_training_polygon():
    _, views = scene()
    first = measure_support_polygon(views)
    views[1]["held_edges_px"] += [13, 8]
    shifted = measure_support_polygon(views)
    assert not shifted["source_checks_passed"]
    assert shifted["held_max_px"] > 10
    assert shifted["corners_m"] == first["corners_m"]


def test_requires_two_independent_views_and_times():
    _, views = scene()
    with pytest.raises(ValueError, match="distinct metric cameras"):
        measure_support_polygon([views[0], views[0]])
    repeated = copy.deepcopy(views)
    repeated[1]["held_frame_id"] = 0
    with pytest.raises(ValueError, match="distinct frames"):
        measure_support_polygon(repeated)
    repeated = copy.deepcopy(views)
    repeated[1]["projection"] = repeated[0]["projection"]
    with pytest.raises(ValueError, match="stereo baseline"):
        measure_support_polygon(repeated)


def test_rejects_missing_side_and_extrapolated_unrelated_edge():
    _, views = scene()
    broken = copy.deepcopy(views)
    broken[0]["edges_px"][1, 1] = broken[0]["edges_px"][1, 0]
    with pytest.raises(ValueError, match="five pixels"):
        measure_support_polygon(broken)
    side = views[0]["edges_px"][0]
    side += (side[1] - side[0]) * 15
    with pytest.raises(ValueError, match="outside"):
        measure_support_polygon(views)
