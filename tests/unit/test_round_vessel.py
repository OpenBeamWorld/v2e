# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from openbeam_v2e.reconstruct.round_vessel import add_round_shell, check_round_shell, measure_round_vessel


def videos(folder, *, blank_second=False):
    cv2 = pytest.importorskip("cv2")
    cameras = {}
    stamps = {}
    angles = np.arange(96) * 2 * np.pi / 96
    circle = np.column_stack([np.cos(angles), np.sin(angles)])
    for name, eye in (("ext1", [0.05, -0.62, 0.52]), ("ext2", [0.86, 0.48, 0.62])):
        eye = np.asarray(eye)
        forward = np.array([0.48, 0.02, 0.045]) - eye
        forward /= np.linalg.norm(forward)
        side = np.cross(forward, [0, 0, 1])
        side /= np.linalg.norm(side)
        rotation = np.vstack([side, np.cross(forward, side), forward])
        pose = np.eye(4)
        pose[:3, :3] = rotation.T
        pose[:3, 3] = eye
        cameras[name] = dict(
            pose_camera_to_base=pose.tolist(), width=640, height=384, fx=660, fy=660, cx=320, cy=192
        )
        p = np.array([[660, 0, 320], [0, 660, 192], [0, 0, 1]]) @ np.column_stack([rotation, -rotation @ eye])
        outlines = []
        for radius, level in ((0.081, 0.055), (0.081 * 0.58, 0.0)):
            xyz = np.column_stack((np.array([0.48, 0.02]) + radius * circle, np.full(len(circle), level)))
            uv = xyz @ p[:, :3].T + p[:, 3]
            outlines.append(np.rint(uv[:, :2] / uv[:, 2, None]).astype(np.int32))
        top, bottom = outlines
        image = np.full((384, 640, 3), 118, np.uint8)
        if not (name == "ext2" and blank_second):
            cv2.fillConvexPoly(
                image, cv2.convexHull(np.vstack([top, bottom])), (213, 215, 212), lineType=cv2.LINE_AA
            )
            cv2.fillConvexPoly(image, top, (174, 174, 173), lineType=cv2.LINE_AA)
            cv2.polylines(image, [top], True, (60, 63, 62), 2, cv2.LINE_AA)
        writer = cv2.VideoWriter(
            str(folder / (name + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 384)
        )
        if not writer.isOpened():
            pytest.skip("OpenCV MPEG-4 video writer unavailable")
        try:
            for i in range(41):
                writer.write(cv2.convertScaleAbs(image, alpha=1 - 0.005 * (i // 15)))
        finally:
            writer.release()
        stamps[name] = (np.arange(41) / 20).tolist()
    (folder / "cameras.json").write_text(json.dumps(cameras))
    (folder / "timestamps.json").write_text(json.dumps(stamps))


def fit(folder, role):
    return measure_round_vessel(
        folder,
        label="white bowl",
        role=role,
        prior_center_xy_m=[0.48, 0.02],
        prior_dimensions_m=[0.15, 0.15, 0.055],
        support_z_m=0.0,
        observed_object_xy_m=[0.483, 0.025],
    )


@pytest.mark.parametrize("role", ["source", "target"])
def test_two_view_metric_fit_and_independent_times(tmp_path, role):
    videos(tmp_path)
    result = fit(tmp_path, role)
    assert result["accepted"]
    assert all(result["evidence"]["checks"].values())
    assert len(set(result["frames"]["ext1"])) == 3
    assert (result["frames"]["ext1"][0] > result["frames"]["ext1"][-1]) == (role == "source")
    geometry = result["geometry"]
    assert np.linalg.norm(np.array(geometry["center_xy_m"]) - [0.48, 0.02]) < 0.01
    assert abs(geometry["rim_radius_m"] - 0.081) < 0.012 and abs(geometry["height_m"] - 0.055) < 0.01


def test_other_view_must_see_vessel(tmp_path):
    videos(tmp_path, blank_second=True)
    result = fit(tmp_path, "target")
    assert not result["accepted"] and "geometry" not in result


def test_requires_distinct_frame_samples_and_metric_inputs(tmp_path):
    with pytest.raises(ValueError, match="finite values"):
        measure_round_vessel(
            tmp_path,
            label="cup",
            role="target",
            prior_center_xy_m=[0.0, np.nan],
            prior_dimensions_m=[0.1, 0.1, 0.1],
            support_z_m=0,
            observed_object_xy_m=[0, 0],
        )
    videos(tmp_path)
    (tmp_path / "timestamps.json").write_text(
        json.dumps(dict(ext1=[0.0, 0.99, 1.0, 1.01], ext2=[0.0, 0.99, 1.0, 1.01]))
    )
    with pytest.raises(ValueError, match="independent source frames"):
        fit(tmp_path, "source")


def test_open_tapered_shell_compiles_and_catches_a_falling_object(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    doc = ET.fromstring(
        '<mujoco><asset/><worldbody><body name="cup" euler="0 0 .2"><geom type="box" size=".1 .1 .1"/></body>'
        '<body name="drop" pos=".01 0 .15"><freejoint/><geom name="probe" type="sphere" size=".006" density="600"/></body></worldbody></mujoco>'
    )
    asset = doc.find("asset")
    body = doc.find("worldbody/body")
    geometry = dict(
        center_xy_m=[0.0, 0.0], support_z_m=0.0, base_radius_m=0.031, rim_radius_m=0.044, height_m=0.09
    )
    thickness = add_round_shell(
        asset, body, **geometry, material={"friction": ".7 .005 .0003", "rgba": ".1 .3 .6 1"}
    )
    assert 0.0018 <= thickness <= 0.005 and len(body.findall("geom")) == 21
    assert all(g.get("rgba") == ".1 .3 .6 1" for g in body.findall("geom"))
    snapshot = ET.tostring(doc)
    with pytest.raises(ValueError, match="already exists"):
        add_round_shell(asset, body, **geometry)
    assert ET.tostring(doc) == snapshot
    scene = tmp_path / "vessel.xml"
    scene.write_bytes(snapshot)
    checked = check_round_shell(scene, body_name="cup", exclude_body="drop", **geometry)
    assert checked["passed"] and len(checked["rays"]) == 14
    ET.SubElement(body, "geom", name="lid", type="box", size=".06 .06 .002", pos="0 0 .045")
    scene.write_bytes(ET.tostring(doc))
    closed = check_round_shell(scene, body_name="cup", exclude_body="drop", **geometry)
    assert not closed["passed"] and all(r["hit"] == "lid" for r in closed["rays"] if r["surface"] == "floor")
    m = mujoco.MjModel.from_xml_string(snapshot.decode())
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    geom = np.array([-1], np.int32)
    depth = mujoco.mj_ray(
        m, d, np.array([0.0, 0.0, 0.1]), np.array([0.0, 0.0, -1.0]), None, 1, m.body("drop").id, geom
    )
    assert m.geom(geom[0]).name == "cup_base" and abs(depth - (0.1 - thickness)) < 1e-6
    for _ in range(int(1.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    assert abs(d.xpos[m.body("drop").id, 2] - (thickness + 0.006)) < 0.002
    assert any(m.geom("probe").id in c.geom and m.geom("cup_base").id in c.geom for c in d.contact)


def test_empty_rim_refines_held_photo_boundaries(tmp_path):
    from openbeam_v2e.reconstruct.rim_refinement import refine_round_rim

    videos(tmp_path)
    geometry = {
        "center_xy_m": [0.492, 0.012],
        "support_z_m": 0.0,
        "base_radius_m": 0.047,
        "rim_radius_m": 0.073,
        "height_m": 0.046,
    }
    result = refine_round_rim(tmp_path, **geometry)
    assert result["accepted"], result
    fitted = result["geometry"]
    assert np.linalg.norm(np.array(fitted["center_xy_m"]) - [0.48, 0.02]) < 0.012
    assert abs(fitted["rim_radius_m"] - 0.081) < 0.008
    assert abs(fitted["height_m"] - 0.055) < 0.012
    assert fitted["base_radius_m"] == geometry["base_radius_m"]
    for row in result["held_views"]:
        fit_indices = set(result["frames"][row["camera"]][:2])
        assert len(row["observations"]) >= 2
        assert all(
            v["frame"] not in fit_indices and v["candidate"] > v["original"]
            for v in row["observations"]
        )


def test_empty_rim_abstains_when_one_camera_has_no_lip(tmp_path):
    from openbeam_v2e.reconstruct.rim_refinement import refine_round_rim

    videos(tmp_path, blank_second=True)
    result = refine_round_rim(
        tmp_path,
        center_xy_m=[0.49, 0.015],
        support_z_m=0.0,
        base_radius_m=0.047,
        rim_radius_m=0.074,
        height_m=0.047,
    )
    assert not result["accepted"]
    assert "geometry" not in result
