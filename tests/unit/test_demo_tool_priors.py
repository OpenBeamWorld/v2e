# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from openbeam_v2e.reconstruct import demo_tool_priors as tools


def fixture(prior, source=False):
    folder = prior / "submission"
    folder.mkdir(parents=True)
    xml = ET.fromstring(
        '<mujoco><compiler angle="radian"/><option timestep=".002"/>'
        '<worldbody><body name="table"><geom name="table" type="box" size=".7 .6 .012" '
        'pos=".48 0 -.012"/></body><body name="moved" pos=".46 .01 .007"><freejoint/>'
        '<geom name="moved_body" type="capsule" size=".007" fromto="-.06 0 0 .06 0 0" '
        'density="520" friction=".6 .004 .0002"/></body></worldbody></mujoco>'
    )
    if source:
        body = ET.SubElement(xml.find("worldbody"), "body", name="source", pos=".46 .01 .036")
        for name, pos, size in (
            ("floor", "0 0 -.034", ".045 .045 .002"),
            ("xlow", "-.043 0 0", ".002 .045 .036"),
            ("xhigh", ".043 0 0", ".002 .045 .036"),
            ("ylow", "0 -.043 0", ".041 .002 .036"),
            ("yhigh", "0 .043 0", ".041 .002 .036"),
        ):
            ET.SubElement(body, "geom", name="source_" + name, type="box", pos=pos, size=size)
    ET.ElementTree(xml).write(folder / "scene.xml")
    (folder / "objects.json").write_text(
        json.dumps({"objects": [{"id": "moved", "label": "the black marker"}]})
    )
    geometry = {
        "moved": {
            "shape": "rod",
            "dimensions_m": [0.133, 0.015, 0.015],
            "rest_support_z_m": 0.004 if source else 0,
            "rgb": [0.11, 0.11, 0.11],
            "measured_geometry": {"centre": [0.46, 0.01, 0.015], "peak": [0.46, 0.01, 0.015], "yaw": 0.55},
        },
        "source": {"shape": "vessel"} if source else None,
    }
    (prior / "geometry.json").write_text(json.dumps(geometry))
    return ET.ElementTree(xml), geometry


def images():
    cv2 = pytest.importorskip("cv2")
    views = []
    center = np.array([0.46, 0.01, 0.007])
    axis = np.array([np.cos(0.55), np.sin(0.55), 0])
    for camera in (np.array([0, -0.65, 0.55]), np.array([0.89, 0.43, 0.64])):
        z = np.array([0.46, 0, 0.04]) - camera
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1])
        x /= np.linalg.norm(x)
        rotation = np.array([x, np.cross(z, x), z])
        K = np.array([[730, 0, 400], [0, 730, 231], [0, 0, 1.0]])
        P = K @ np.column_stack([rotation, -rotation @ camera])
        frames = []
        for offset in (np.zeros(3), np.array([0.14, 0.17, 0])):
            rings = [
                center
                + offset
                + axis * h
                + np.array([0, 0, 1.0]) * 0.007 * np.cos(t)
                + np.cross(axis, [0, 0, 1.0]) * 0.007 * np.sin(t)
                for h in (-0.0665, 0.0665)
                for t in np.arange(32) * 2 * np.pi / 32
            ]
            q = np.asarray(rings) @ P[:, :3].T + P[:, 3]
            photo = np.full((462, 800, 3), 174, np.uint8)
            cv2.fillConvexPoly(
                photo,
                cv2.convexHull(np.rint(q[:, :2] / q[:, 2, None]).astype(np.int32)),
                (21, 22, 24),
                lineType=cv2.LINE_AA,
            )
            frames.append(photo)
        photo = cv2.GaussianBlur(frames[0], (3, 3), 0.65)
        gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32)
        features = {
            "image": photo,
            "delta": np.clip(np.max(abs(photo.astype(float) - frames[1]), axis=2) / 65, 0, 1).astype(
                np.float32
            ),
            "dx": cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
            "dy": cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
        }
        views.append(
            {
                "P": P,
                "camera": camera,
                "phases": [features, features],
                "shape": (800, 462),
                "indices": [1, 3, 26, 29],
            }
        )
    return views


def test_supported_occluded_tool_reconstruction_through_public_entry(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    inputs = tmp_path / "input"
    inputs.mkdir()
    prior = tmp_path / "prior"
    fixture(prior)
    before = (prior / "submission/scene.xml").read_bytes()
    frames = images()
    monkeypatch.setattr(tools, "camera_frames", lambda folder: frames)
    out = tmp_path / "new"
    row = tools.reconstruct(inputs, prior, out)
    assert row["state"] == "revised" and row["selected"]["mode"] == "horizontal"
    assert row["selected"]["passive"]["passed"] and row["selected"]["passive"]["contact_bodies"] == ["table"]
    assert row["class_prior"] == {"length_m": 0.133, "radius_m": 0.0075}
    np.testing.assert_allclose(
        abs(np.dot(row["selected"]["axis"], [np.cos(0.55), np.sin(0.55), 0.0])), 1, atol=0.01
    )
    assert (prior / "submission/scene.xml").read_bytes() == before
    assert json.loads((out / "objects.json").read_bytes()) == {
        "objects": [{"id": "moved", "label": "the black marker"}]
    }


def test_leaning_candidate_rests_on_observed_receptacle(tmp_path):
    pytest.importorskip("mujoco")
    tree, geometry = fixture(tmp_path / "prior", True)
    cup = tools._source_box(tree)
    proposed = tools.propose("marker", geometry, cup)
    from copy import deepcopy

    found = False
    for hypothesis in [row for row in proposed if row[0] == "leaning in source"][:12]:
        trial = deepcopy(tree)
        tools._reshape(trial, hypothesis, "marker")
        path = tmp_path / "lean.xml"
        trial.write(path)
        physics = tools._passive(path, cup)
        if physics["passed"]:
            assert "source" in physics["contact_bodies"]
            assert 0 < hypothesis[2][2] < 1
            found = True
            break
    assert found


def test_unrelated_object_retains_original_and_refuses_an_existing_output(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    prior = tmp_path / "prior"
    fixture(prior)
    manifest = prior / "submission/objects.json"
    manifest.write_text(json.dumps({"objects": [{"id": "moved", "label": "the pencil case"}]}))
    out = tmp_path / "new"
    row = tools.reconstruct(inputs, prior, out)
    assert row["state"] == "original"
    for p in (prior / "submission").iterdir():
        assert p.read_bytes() == (out / p.name).read_bytes()
    with pytest.raises(FileExistsError):
        tools.reconstruct(inputs, prior, out)
