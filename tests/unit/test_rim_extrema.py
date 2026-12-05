# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from openbeam_v2e.reconstruct.rim_extrema import measure_rim_extrema
from openbeam_v2e.reconstruct.round_vessel import add_round_shell, check_round_shell


CENTER = np.array([.4, .02, .06])
PRIORS = dict(support_z_m=-.02, base_radius_m=.04)


def camera(eye, focal):
    forward = CENTER - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    intrinsics = [[focal, 2., 320.], [0., 1.1*focal, 240.], [0., 0., 1.]]
    return intrinsics @ np.column_stack([rotation, -rotation @ eye])


def observe(p, center):
    # Independently sample the rim. Do not use the estimator's tangent equations.
    a = np.arange(8192) * np.pi / 4096
    points = center + .055 * np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)])
    q = points @ p[:, :3].T + p[:, 3]
    uv = q[:, :2] / q[:, 2:]
    return [*uv.min(axis=0), *uv.max(axis=0)]


def observations(second_eye=(.9, .2, .65), focal=525., motion=0.):
    views = []
    for i, eye in enumerate(((.2, -.7, .47), second_eye)):
        p = camera(eye, focal) * (1 + 4*i)
        train, held = observe(p, CENTER), observe(p, CENTER + [0, motion, 0])
        train[i] = held[3-i] = None
        views.append(dict(id=f"camera{i}", projection=p.tolist(), frame_id=1, held_frame_id=9,
                          extrema_px=train, held_extrema_px=held))
    return views


def test_different_clipped_extrema_each_time_and_camera():
    r = measure_rim_extrema(observations(), **PRIORS)
    assert r["accepted"] and r["priors"] == PRIORS
    assert r["geometry"]["center_xy_m"] == pytest.approx(CENTER[:2], abs=1e-7)
    assert r["geometry"]["height_m"] == pytest.approx(.08, abs=1e-7)
    assert r["geometry"]["rim_radius_m"] == pytest.approx(.055, abs=1e-7)
    assert r["evidence"]["held_max_px"] < .001
    assert r["evidence"]["visible_extrema"] == [[3, 3], [3, 3]]
    json.dumps(r, allow_nan=False)


def test_generated_shell_has_open_floor_and_walls(tmp_path):
    pytest.importorskip("mujoco")
    geometry = measure_rim_extrema(observations(), **PRIORS)["geometry"]
    scene = ET.fromstring('<mujoco><asset/><worldbody><body name="pot"/></worldbody></mujoco>')
    add_round_shell(scene.find("asset"), scene.find(".//body"), **geometry)
    dest = tmp_path/"scene.xml"
    ET.ElementTree(scene).write(dest)
    check = check_round_shell(dest, body_name="pot", **geometry)
    assert check["passed"] and len(check["rays"]) == 14


@pytest.mark.parametrize("kwargs,check", [
    ({"second_eye": (.202, -.7, .47)}, "parallax"),
    ({"second_eye": (.9, .2, .07)}, "visible_opening"),
    ({"focal": 50.}, "resolved"),
    ({"motion": .02}, "repeated_rim"),
])
def test_ambiguous_or_moving_rims_produce_no_geometry(kwargs, check):
    r = measure_rim_extrema(observations(**kwargs), **PRIORS)
    assert not r["accepted"] and "geometry" not in r
    assert not r["evidence"]["checks"][check]


def test_missing_and_conflicting_extrema_or_impossible_support():
    views = observations()
    views[0]["extrema_px"][1] = None
    assert not measure_rim_extrema(views, **PRIORS)["accepted"]
    views = observations()
    views[0]["held_extrema_px"][1] -= 16
    assert not measure_rim_extrema(views, **PRIORS)["evidence"]["checks"]["reprojection"]
    assert not measure_rim_extrema(observations(), support_z_m=.06, base_radius_m=.04)["accepted"]
    assert not measure_rim_extrema(observations(second_eye=(.9, .2, 0.)), **PRIORS)["accepted"]


@pytest.mark.parametrize("field,value", [
    ("id", "camera0"), ("frame_id", 9), ("held_frame_id", -1),
    ("projection", np.zeros((3, 4))), ("extrema_px", [False, 1, 4, 6]),
    ("extrema_px", [0, 3, 3, 2]), ("held_extrema_px", [1., 3., np.nan, 4.]),
])
def test_malformed_views(field, value):
    views = observations()
    views[1][field] = value
    with pytest.raises(ValueError):
        measure_rim_extrema(views, **PRIORS)


def test_coincident_cameras_and_invalid_priors():
    with pytest.raises(ValueError, match="baseline"):
        measure_rim_extrema(observations(second_eye=(.2, -.7, .47)), **PRIORS)
    for base in (None, -1., True, np.inf):
        with pytest.raises(ValueError):
            measure_rim_extrema(observations(), support_z_m=0., base_radius_m=base)
