# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import copy

import numpy as np
import pytest

from openbeam_v2e.reconstruct.support_polygon import estimate_support_span, measure_support_polygon, trace_support_end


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


def end_views(axis):
    views = []
    # Parallel overhead cameras view opposite ends of a long support.
    for i, sign in enumerate((-1., 1.)):
        origin = np.zeros(3)
        origin[axis], origin[2] = sign * .7, 1.
        p = np.diag([300, -300, -1]) @ np.column_stack((np.eye(3), -origin))
        corners = np.zeros((2, 3))
        corners[:, axis] = sign
        corners[:, 1 - axis] = [-.25, .25]
        cam = corners @ p[:, :3].T + p[:, 3]
        px = cam[:, :2] / cam[:, 2:]
        views.append(dict(id=i, projection=p, frames=[
            dict(frame_id=0, edge_px=px), dict(frame_id=20, edge_px=px[::-1].copy())]))
    return views


@pytest.mark.parametrize("axis", [0, 1])
def test_opposite_ends_extend_only_one_axis_and_allow_for_uncertainty(axis):
    prior = np.array([[-.25, -.25], [.25, .25]])
    views = end_views(axis)
    fit = estimate_support_span(views[::-1], xy_bounds_m=prior, plane_z_m=0, axis=axis)
    assert fit["source_checks_passed"]
    bounds = np.array(fit["xy_bounds_m"])
    assert -1 < bounds[0, axis] < -.97 and .97 < bounds[1, axis] < 1
    np.testing.assert_array_equal(bounds[:, 1 - axis], prior[:, 1 - axis])
    exact = estimate_support_span(views, xy_bounds_m=prior, plane_z_m=0, axis=axis,
                                  plane_error_m=0, edge_error_px=0)
    np.testing.assert_allclose(np.array(exact["xy_bounds_m"])[:, axis], [-1, 1])


def test_inconsistent_or_unrelated_end_estimates_leave_bounds_unchanged():
    bounds = [[-.25, -.25], [.25, .25]]
    for shift, frames in [([0, 5], [1]), ([100, 0], [0, 1]), ([0, -600], [0, 1])]:
        views = end_views(1)
        for i in frames:
            views[0]["frames"][i]["edge_px"] += shift
        fit = estimate_support_span(views, xy_bounds_m=bounds, plane_z_m=0, axis=1)
        assert not fit["source_checks_passed"]
        assert fit["xy_bounds_m"] == bounds
    with pytest.raises(ValueError, match="ray misses"):
        estimate_support_span(end_views(1), xy_bounds_m=bounds, plane_z_m=2., axis=1)
    views = end_views(1)
    views[0]["frames"][1]["frame_id"] = 0
    with pytest.raises(ValueError, match="distinct frames"):
        estimate_support_span(views, xy_bounds_m=bounds, plane_z_m=0., axis=1)


def test_partial_occlusion_vertical_edge_and_truncated_search():
    pytest.importorskip("cv2")
    gray = np.full((150, 200), 200, dtype=np.uint8)
    edge = np.array([[20, 52], [180, 52]])
    assert trace_support_end(gray, edge) is None
    gray[50:] = 20
    gray[:, 70:100] = 100
    found = trace_support_end(gray, edge)
    assert .7 < found["fraction"] < .9
    np.testing.assert_allclose(np.array(found["edge_px"])[:, 1], 50, atol=1.1)
    vertical = trace_support_end(gray.T, edge[::-1, ::-1])
    np.testing.assert_allclose(np.array(vertical["edge_px"])[::-1, ::-1], found["edge_px"])
    assert trace_support_end(gray, [[10, 3], [50, 3]]) is None
    with pytest.raises(ValueError, match="in the frame"):
        trace_support_end(gray, [[-1, 50], [50, 50]])
