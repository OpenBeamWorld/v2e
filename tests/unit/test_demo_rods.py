# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Finite tool reconstruction from independently calibrated video samples."""

import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from openbeam_v2e.reconstruct import demo_rods
from openbeam_v2e.reconstruct.geom import Camera, Intrinsics


def write_package(base, label):
    base.mkdir()
    (base / "objects.json").write_text(json.dumps({"objects": [{"id": "moved", "label": label}]}))
    (base / "scene.xml").write_text(
        '<mujoco><option timestep=".002"/><worldbody>'
        '<body name="table" pos=".45 0 0"><geom name="support" type="box" size=".35 .35 .015"/></body>'
        '<body name="moved" pos=".48 0 .022"><freejoint/><geom type="capsule" size=".006" '
        'fromto="-.04 0 0 .04 0 0"/></body></worldbody></mujoco>'
    )


def sample_cameras():
    cameras = []
    for eye in ([0.05, -0.61, 0.53], [0.15, 0.60, 0.57]):
        eye = np.asarray(eye)
        forward = np.array([0.46, -0.025, 0.10]) - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        cameras.append(
            Camera(
                Intrinsics(512, 288, 390.0, 256.0, 144.0),
                np.stack([right, np.cross(forward, right), forward]),
                eye,
            )
        )
    return cameras


def source_sequence(cameras, center, axis, count, offset):
    cv2 = pytest.importorskip("cv2")
    # Project the full metric capsule silhouette, including its rounded ends.
    polar, azimuth = np.meshgrid(np.linspace(0, np.pi, 19), np.linspace(0, 2 * np.pi, 33)[:-1])
    sphere = np.column_stack(
        [
            (np.sin(polar) * np.cos(azimuth)).ravel(),
            (np.sin(polar) * np.sin(azimuth)).ravel(),
            np.cos(polar).ravel(),
        ]
    )
    radius, length = 0.007, 0.145
    points = np.vstack([center + sign * (length / 2 - radius) * axis + radius * sphere for sign in (-1, 1)])
    views = []
    for name, camera in zip(("ext1", "ext2"), cameras):
        pixels, depth = camera.project(points)
        assert np.all(depth > 0)
        background = np.full((288, 512, 3), 96, np.uint8)
        image = background.copy()
        hull = cv2.convexHull(np.rint(pixels).astype("int32"))
        cv2.fillConvexPoly(image, hull, (54, 178, 44))
        views.append(
            {
                "name": name,
                "cam": camera,
                "frames": [image] * 3 + [background] * (count - 3),
                "indices": list(range(offset, offset + 2 * count, 2)),
            }
        )
    return views


def test_held_out_views_recover_free_capsule(tmp_path, monkeypatch):
    mujoco = pytest.importorskip("mujoco")
    center = np.array([0.46, -0.025, 0.022])
    axis = np.array([np.cos(0.3), np.sin(0.3), 0.0])
    cameras = sample_cameras()
    train = source_sequence(cameras, center, axis, 14, 0)
    held = source_sequence(cameras, center, axis, 13, 1)
    for first, other in zip(train, held):
        assert not set(first["indices"]).intersection(other["indices"])
    monkeypatch.setattr(demo_rods, "sample_views", lambda _: (train, held))
    base = tmp_path / "base"
    write_package(base, "green marker")
    output = tmp_path / "reconstruction"
    row = demo_rods.reconstruct(tmp_path / "input", base, output)
    assert row["state"] == "revised", row
    fit = row["applied"]
    np.testing.assert_allclose(fit["centre"], center, atol=0.005)
    assert demo_rods.angles(fit["axis"], axis) < 3
    assert fit["radius_m"] == pytest.approx(0.007, abs=0.002)
    assert fit["total_length_m"] == pytest.approx(0.145, abs=0.012)
    assert row["passive"]["finite"]
    assert all(
        0.60 <= x["width_ratio"] <= 1.5
        for check in ("primary", "validation")
        for x in row[check]["width_reprojection"]
    )
    assert mujoco.MjModel.from_xml_path(str(output / "scene.xml")).njnt == 1
    assert ET.parse(base / "scene.xml").find(".//body[@name='moved']").get("pos") == ".48 0 .022"
    with pytest.raises(FileExistsError):
        demo_rods.reconstruct(tmp_path / "input", base, output)


def test_independent_centre_disagreement_retains_whole_package(tmp_path, monkeypatch):
    center = np.array([0.46, -0.025, 0.022])
    axis = np.array([np.cos(0.3), np.sin(0.3), 0.0])
    cams = sample_cameras()
    view1 = source_sequence(cams, center, axis, 14, 0)
    view2 = source_sequence(cams, center + [0.035, 0, 0], axis, 13, 1)
    monkeypatch.setattr(demo_rods, "sample_views", lambda _: (view1, view2))
    base = tmp_path / "base"
    write_package(base, "green marker")
    output = tmp_path / "output"
    row = demo_rods.reconstruct(tmp_path / "input", base, output)
    assert row["state"] == "independent_shape_disagreement", row
    assert row["independent_errors"]["centre_m"] > 0.016
    assert (base / "scene.xml").read_bytes() == (output / "scene.xml").read_bytes()


def test_non_round_tool_and_unsupported_contact_geometry(tmp_path):
    base = tmp_path / "base"
    write_package(base, "white fork")
    assert (
        demo_rods.reconstruct(tmp_path / "input", base, tmp_path / "a")["state"]
        == "outside_round_tool_family"
    )
    (base / "objects.json").write_text(json.dumps({"objects": [{"id": "moved", "label": "black pen"}]}))
    scene = ET.parse(base / "scene.xml")
    scene.find(".//geom[@name='support']").set("euler", "0 0 0.2")
    scene.write(base / "scene.xml")
    assert demo_rods.reconstruct(tmp_path / "input", base, tmp_path / "b")["state"] == "unsupported_geometry"


def test_timestamp_sampling_is_disjoint_in_both_cameras(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    cameras = sample_cameras()
    calibration = {}
    for name, camera in zip(("ext1", "ext2"), cameras):
        pose = np.eye(4)
        pose[:3, :3] = camera.R_cw.T
        pose[:3, 3] = camera.centre
        calibration[name] = {
            "width": 512,
            "height": 288,
            "fx": 390,
            "fy": 390,
            "cx": 256,
            "cy": 144,
            "pose_camera_to_base": pose.tolist(),
        }
    (tmp_path / "cameras.json").write_text(json.dumps(calibration))
    timing = {"ext1": np.linspace(0, 2, 81).tolist(), "ext2": np.linspace(0.01, 2.01, 81).tolist()}
    (tmp_path / "timestamps.json").write_text(json.dumps(timing))

    class Stream:
        def __init__(self, _):
            self.index = 0

        def set(self, _, index):
            self.index = index

        def read(self):
            return True, np.full((288, 512, 3), self.index, dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Stream)
    fitting, validation = demo_rods.sample_views(tmp_path)
    for first, other in zip(fitting, validation):
        assert len(first["indices"]) == 14 and len(other["indices"]) == 13
        assert set(first["indices"]).isdisjoint(other["indices"])
        assert [im[0, 0, 0] for im in other["frames"]] == other["indices"]
    (tmp_path / "timestamps.json").write_text(json.dumps({"ext1": [0, 1], "ext2": [0, 1]}))
    assert demo_rods.sample_views(tmp_path) is None
