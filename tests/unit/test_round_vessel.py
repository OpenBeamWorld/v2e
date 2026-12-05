# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from openbeam_v2e.reconstruct.round_vessel import (
    add_free_round_shell,
    add_round_shell,
    check_round_shell,
    measure_round_vessel,
)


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


_CYLINDER = {
    "center_xy_m": [0, 0],
    "support_z_m": 0,
    "base_radius_m": 0.04,
    "rim_radius_m": 0.04,
    "height_m": 0.09,
}


def test_free_shell_moments_match_a_disk_and_hollow_cylinder():
    body, asset = ET.Element("body", name="cup"), ET.Element("asset")
    density = 900
    t = add_free_round_shell(asset, body, **_CYLINDER, density_kg_m3=density)
    r, h = _CYLINDER["rim_radius_m"], _CYLINDER["height_m"]
    floor_mass = density * np.pi * r**2 * t
    wall_mass = density * np.pi * (r**2 - (r - t) ** 2) * (h - t)
    z1, z2 = (t - h) / 2, t / 2
    z = (floor_mass * z1 + wall_mass * z2) / (floor_mass + wall_mass)
    axial = (floor_mass * r**2 + wall_mass * (r**2 + (r - t) ** 2)) / 2
    transverse = (
        axial / 2
        + floor_mass * (t**2 / 12 + (z1 - z) ** 2)
        + wall_mass * ((h - t) ** 2 / 12 + (z2 - z) ** 2)
    )
    inertial = body.find("inertial")
    assert float(inertial.get("mass")) == pytest.approx(floor_mass + wall_mass, rel=1e-12)
    np.testing.assert_allclose(np.fromstring(inertial.get("pos"), sep=" "), [0, 0, z], rtol=1e-12)
    np.testing.assert_allclose(
        np.fromstring(inertial.get("diaginertia"), sep=" "), [transverse, transverse, axial], rtol=1e-12
    )
    assert len(body.findall("freejoint")) == 1
    assert all(geom.get("mass") == "0" for geom in body.findall("geom"))


@pytest.mark.parametrize("base,rim", [(0.031, 0.044), (0.044, 0.031)])
def test_tapered_free_shell_volume_and_compiled_aperture(tmp_path, base, rim):
    mujoco = pytest.importorskip("mujoco")
    doc = ET.fromstring('<mujoco><asset/><worldbody><body name="cup"/></worldbody></mujoco>')
    geo = dict(
        _CYLINDER, base_radius_m=base, rim_radius_m=rim, support_z_m=0.04, center_xy_m=[0.02, -0.03]
    )
    density = 1100
    t = add_free_round_shell(doc.find("asset"), doc.find("worldbody/body"), **geo, density_kg_m3=density)
    h = geo["height_m"]

    def solid_volume(b, r, height):
        return np.pi * height * (b**2 + b * r + r**2) / 3

    inner_base = base + (rim - base) * t / h - t
    expected = density * (solid_volume(base, rim, h) - solid_volume(inner_base, rim - t, h - t))
    scene = tmp_path / "cup.xml"
    scene.write_bytes(ET.tostring(doc))
    model = mujoco.MjModel.from_xml_path(str(scene))
    assert model.body_mass[model.body("cup").id] == pytest.approx(expected, rel=1e-12)
    assert model.nv == 6
    assert check_round_shell(scene, body_name="cup", **geo)["passed"]


def test_passive_pinch_and_release_preserve_previous_mass():
    mujoco = pytest.importorskip("mujoco")
    doc = ET.fromstring(
        '<mujoco><asset/><worldbody><geom name="table" type="plane" size="1 1 .1"/>'
        '<body name="cup"><freejoint name="cup_joint"/>'
        '<geom type="cylinder" size=".04 .045" density="350"/></body></worldbody></mujoco>'
    )
    world = doc.find("worldbody")
    original = mujoco.MjModel.from_xml_string(ET.tostring(doc).decode())
    mass = original.body_mass[original.body("cup").id]
    add_free_round_shell(
        doc.find("asset"),
        world.find("body"),
        **dict(_CYLINDER, support_z_m=0.075),
        mass_kg=mass,
        material={"friction": ".7 .005 .0001"},
    )
    # Preloaded sliding pads support the cup by friction, with no force applied to the cup.
    for side in (-1, 1):
        x = side * (0.04 * np.cos(np.pi / 20) + 0.004)
        finger = ET.SubElement(world, "body", pos=f"{x} 0 .120")
        ET.SubElement(
            finger,
            "joint",
            name=f"jaw{side}",
            type="slide",
            axis=f"{side} 0 0",
            stiffness="500",
            springref="-.01",
            damping="1.5",
        )
        ET.SubElement(finger, "geom", name=f"pad{side}", type="box", size=".004 .005 .016", mass=".05")
    model = mujoco.MjModel.from_xml_string(ET.tostring(doc).decode())
    cup = model.body("cup").id
    assert model.body_mass[cup] == mass
    assert model.joint("cup_joint").type[0] == mujoco.mjtJoint.mjJNT_FREE
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=200)
    assert abs(data.xpos[cup, 2] - 0.12) < 0.004
    for side in (-1, 1):
        pad = model.geom(f"pad{side}").id
        assert any(pad in c.geom and cup in model.geom_bodyid[c.geom] for c in data.contact)
        data.qfrc_applied[model.joint(f"jaw{side}").dofadr] = 15
    mujoco.mj_step(model, data, nstep=300)
    assert abs(data.xpos[cup, 2] - 0.045) < 0.001
    assert np.isfinite(data.qpos).all() and np.linalg.norm(data.qvel[:6]) < 0.01
    assert any(
        model.geom("table").id in c.geom and cup in model.geom_bodyid[c.geom] for c in data.contact
    )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"mass_kg": 0},
        {"density_kg_m3": -1},
        {"mass_kg": np.inf},
        {"density_kg_m3": np.nan},
        {"density_kg_m3": 700, "mass_kg": 0.1},
        {"mass_kg": 0.1, "material": {"density": "700"}},
    ],
)
def test_free_shell_requires_a_single_valid_mass_source(options):
    body, asset = ET.Element("body", name="cup"), ET.Element("asset")
    with pytest.raises(ValueError):
        add_free_round_shell(asset, body, **_CYLINDER, **options)
    assert len(asset) == len(body) == 0


@pytest.mark.parametrize(
    "xml",
    [
        '<body name="cup" euler="15 0 0"/>',
        '<body name="cup" mocap="true"/>',
        '<body name="cup"><inertial mass="1"/></body>',
        '<body name="cup"><joint type="hinge"/></body>',
        '<body name="cup"><freejoint/><freejoint/></body>',
        '<body name="cup"><body name="handle"/></body>',
    ],
)
def test_free_shell_preserves_unsupported_bodies(xml):
    body, asset = ET.fromstring(xml), ET.Element("asset")
    before = ET.tostring(body)
    with pytest.raises(ValueError):
        add_free_round_shell(asset, body, **_CYLINDER, mass_kg=0.1)
    assert ET.tostring(body) == before and len(asset) == 0


def test_fixed_shell_still_rejects_movable_bodies():
    body, asset = ET.fromstring('<body name="cup"><freejoint/></body>'), ET.Element("asset")
    with pytest.raises(ValueError, match="fixed"):
        add_round_shell(asset, body, **_CYLINDER)
    assert body.find("freejoint") is not None and len(asset) == 0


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
