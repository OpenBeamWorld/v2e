# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import pytest

pytest.importorskip("cv2")
mujoco = pytest.importorskip("mujoco")
from openbeam_v2e.reconstruct import demo_motion as motion
from openbeam_v2e.reconstruct import demo_workspace as workspace


def test_workspace_returns_motion_measurements_without_moving_any_body(tmp_path, monkeypatch):
    source = tmp_path / "prior"
    source.mkdir()
    xml = b'<mujoco><worldbody><body name="moved" pos="0 0 .025"/></worldbody></mujoco>'
    (source / "scene.xml").write_bytes(xml)
    inputs = tmp_path / "video"
    inputs.mkdir()

    def build(_inputs, baseline, candidate):
        shutil.copytree(baseline, candidate)
        return {}

    report = {"tracked_patch_xy_m": [0.36, -0.13], "cluster": 3}
    monkeypatch.setattr(workspace, "_build", build)
    monkeypatch.setattr(motion, "estimate", lambda *_: report)
    target = tmp_path / "result"
    assert workspace.reconstruct(inputs, source, target, measure_pickup_motion=True) == {
        "pickup_motion": report
    }
    assert (target / "scene.xml").read_bytes() == xml


def test_triangulates_rising_features_and_rejects_static_or_wrong_matches():
    left = np.array([[620, 0, 190, 0], [0, 620, 110, 0], [0, 0, 1, 0]], float)
    right = left.copy()
    right[0, 3] = -130.0
    starts = np.array([[0.31, -0.04, 1.06], [0.33, -0.02, 1.06], [0.32, 0.01, 1.07], [0.345, 0.04, 1.08]])
    progress = np.maximum(0, np.arange(25) - 5) / 19
    xyz = starts[:, None, :] + progress[None, :, None] * np.array([0.11, 0.04, 0.07])
    a, _ = motion.project(xyz, left)
    b, _ = motion.project(xyz, right)
    found = motion.correspond(a, b, left, right, [0.32, 0.0], 1.0)
    assert len(found) == 4
    for _, i, j, start, _ in found:
        assert i == j
        np.testing.assert_allclose(start, starts[i], atol=1e-6)
    assert not motion.correspond(
        np.repeat(a[:, :1], 25, axis=1), np.repeat(b[:, :1], 25, axis=1), left, right, [0.32, 0.0], 1.0
    )
    b[:, :, 1] += 50.0
    assert not motion.correspond(a, b, left, right, [0.32, 0.0], 1.0)


def test_pose_change_must_retain_passive_support(tmp_path):
    baseline = tmp_path / "before"
    baseline.mkdir()
    (baseline / "README.md").write_text("Synthetic support.\n")
    (baseline / "scene.xml").write_text(
        '<mujoco><worldbody><geom name="table" type="box" pos="0 0 -.01" size=".09 .09 .01"/><body name="moved" pos="0 0 .025"><freejoint/><geom type="box" size=".025 .025 .025"/></body></worldbody></mujoco>'
    )
    proposal = {"tracked_patch_xy_m": [0.026, 0.0], "prior_xy": [0.0, 0.0], "cluster": 4}
    good = tmp_path / "supported"
    assert motion.apply(proposal, baseline, good)["status"] == "revised"
    assert mujoco.MjModel.from_xml_path(str(good / "scene.xml")).njnt == 1
    assert ET.parse(baseline / "scene.xml").find("worldbody/body").get("pos") == "0 0 .025"
    bad = tmp_path / "unsupported"
    assert (
        motion.apply({**proposal, "tracked_patch_xy_m": [0.20, 0.01]}, baseline, bad)["status"]
        == "unsupported_passive_pose"
    )
    assert not bad.exists()
