# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
mujoco = pytest.importorskip("mujoco")
from openbeam_v2e.reconstruct import demo_solids as solids


def camera(eye):
    eye = np.asarray(eye)
    forward = np.array([0.43, 0, 0.03]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    camera_rotation = np.stack([right, np.cross(forward, right), forward])
    k = np.array([[550, 0, 320], [0, 550, 180], [0, 0, 1.0]])
    return k @ np.column_stack([camera_rotation, -camera_rotation @ eye])


def test_two_observed_cubes_replace_an_ellipsoid_and_abstain_on_unchanged_pixels(tmp_path, monkeypatch):
    base = tmp_path / "source"
    base.mkdir()
    (base / "scene.xml").write_text(
        '<mujoco><option timestep=".002"/><worldbody><body name="table" pos=".43 0 -.015">'
        '<geom name="support" type="box" size=".40 .35 .015"/></body>'
        '<body name="moved" pos=".39 -.03 .022"><freejoint/><geom type="ellipsoid" size=".03 .017 .022"/></body>'
        '<body name="target" pos=".49 .03 .026"><geom type="box" size=".028 .02 .026"/></body></worldbody></mujoco>'
    )
    (base / "README.md").write_text("Synthetic two-cube scene.\n")
    roles = [{"id": "moved", "label": "orange cube"}, {"id": "target", "label": "green cube"}]
    (base / "objects.json").write_text(json.dumps({"objects": roles}))
    moved = np.array([0.38, -0.034, 0.019, 0.038, 0.13])
    target = np.array([0.48, 0.037, 0.024, 0.048, -0.22])
    views = []
    for eye in ((0.16, -0.70, 0.42), (0.65, 0.62, 0.39)):
        proj = camera(eye)
        still = np.full((360, 640, 3), 130, "uint8")
        target_pixels = cv2.convexHull(
            np.rint(solids.project(solids.corners(target, True), proj)).astype("int32")
        )
        moved_pixels = cv2.convexHull(
            np.rint(solids.project(solids.corners(moved, True), proj)).astype("int32")
        )
        cv2.fillConvexPoly(still, target_pixels, (32, 167, 41))
        initial = still.copy()
        cv2.fillConvexPoly(initial, moved_pixels, (12, 53, 228))
        views.append(([initial, initial, still, still], proj))
    monkeypatch.setattr(solids, "camera_frames", lambda _: views)
    measurements = solids.detect(tmp_path, base)
    for name, expected in (("moved", moved), ("target", target)):
        assert measurements[name] is not None
        np.testing.assert_allclose(measurements[name]["center"], expected[:3], atol=0.003)
        np.testing.assert_allclose(measurements[name]["size"], expected[3], atol=0.004)
    out = tmp_path / "candidate"
    assert solids.apply(measurements, base, out)["status"] == "revised"
    assert ET.parse(out / "scene.xml").find("worldbody/body[@name='moved']/geom").get("type") == "box"
    assert ET.parse(base / "scene.xml").find("worldbody/body[@name='moved']/geom").get("type") == "ellipsoid"
    assert mujoco.MjModel.from_xml_path(str(out / "scene.xml")).njnt == 1
    unchanged = [([f[0]] * 4, p) for f, p in views]
    assert solids.fit(unchanged, moved[:3], "orange", True, True) is None


def test_single_unsupported_box_keeps_original_submission(tmp_path):
    source = tmp_path / "baseline"
    source.mkdir()
    (source / "scene.xml").write_text(
        '<mujoco><worldbody><body name="target" pos="0 0 -.01"><geom name="support" type="box" size=".3 .3 .01"/></body><body name="moved" pos="0 0 .025"><freejoint/><geom type="box" size=".025 .025 .025"/></body></worldbody></mujoco>'
    )
    measurement = {"moved": {"size": [0.05, 0.05, 0.05], "center": [0.02, 0.01, 0.20], "yaw": 0.0}}
    assert solids.apply(measurement, source, tmp_path / "new") == {"status": "unsupported_source_height"}
    assert not (tmp_path / "new").exists()
