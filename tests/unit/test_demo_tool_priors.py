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


@pytest.mark.parametrize("aligned", [False, True])
def test_cylinder_pose_from_two_views_preserves_the_fixture_and_rejects_ambiguous_marks(tmp_path, monkeypatch, aligned):
    pytest.importorskip("mujoco")
    from scipy.spatial.transform import Rotation
    from openbeam_v2e.reconstruct import round_vessel
    from openbeam_v2e.reconstruct._banded_tool import _project

    prior = tmp_path / "prior"
    tree, _ = fixture(prior, source=True)
    original = prior / "submission/scene.xml"
    geom = tree.find(".//geom[@name='moved_body']")
    defaults = ET.SubElement(ET.SubElement(tree.getroot(), "default"), "default", {"class": "marker"})
    ET.SubElement(defaults, "geom", type="cylinder", size=".007 .06")
    del geom.attrib["type"], geom.attrib["size"]
    geom.set("class", "marker")
    rotation = Rotation.from_rotvec([0., 0., .8 if aligned else 0.])
    if aligned:
        tree.find("compiler").set("alignfree", "true")
        moved = tree.find(".//body[@name='moved']")
        moved.find("freejoint").set("align", "true")
        moved.set("quat", " ".join(map(str, np.roll(rotation.as_quat(), 1))))
    geom.set("fromto", ".010 0 0 .130 0 0")  # body origin need not be the cylinder midpoint
    tree.write(original)
    frames, prompt = [], {}
    tip = np.array([.48, .02, .07])
    inward = np.array([.60, -.55, -.20])
    inward /= np.linalg.norm(inward)
    for index, view in enumerate(images()):
        # Different visible points along the shaft, as when a rim hides its lower half.
        shaft = tip + (.030 + index * .018) * inward
        a, b = _project(np.array([tip, shaft]), view["P"]).tolist()
        name = f"ext{index + 1}"
        prompt[name] = {"frame": 0, "cap": a, "shaft": b}
        frames.append((name, view["P"], view["camera"], view["shape"], [0], []))
    monkeypatch.setattr(round_vessel, "_video_frames", lambda folder, fractions: frames)
    out = tmp_path / "revised"
    evidence = tools.reconstruct(tmp_path / "input", prior, out, cylinder_pose_prompt=prompt)
    assert evidence["state"] == "revised"
    assert evidence["end_face_ray_gap_m"] < 1e-8
    result = ET.parse(out / "scene.xml")
    body = result.find(".//body[@name='moved']")
    actual_geom = body.find("geom")
    ends = np.asarray(actual_geom.get("fromto").split(), float).reshape(2, 3)
    ends = rotation.apply(ends) + np.fromstring(body.get("pos"), sep=" ")
    np.testing.assert_allclose(ends, [tip + .12 * inward, tip], atol=1e-8)
    assert {k: v for k, v in geom.attrib.items() if k != "fromto"} == {
        k: v for k, v in actual_geom.attrib.items() if k != "fromto"}
    for name in ("source", "table"):
        key = f".//body[@name='{name}']"
        assert ET.tostring(tree.find(key)) == ET.tostring(result.find(key))
    assert (out / "objects.json").read_bytes() == (prior / "submission/objects.json").read_bytes()

    cap, shaft = (np.asarray(prompt["ext2"][k]) for k in ("cap", "shaft"))
    prompt["ext2"]["shaft"] = (2 * cap - shaft).tolist()
    ambiguous = tmp_path / "ambiguous"
    assert tools.reconstruct(tmp_path / "input", prior, ambiguous, cylinder_pose_prompt=prompt)["state"] == "original"
    assert (ambiguous / "scene.xml").read_bytes() == original.read_bytes()
    # A collinear mark far past the hidden tip is inconsistent even if its direction agrees.
    prompt["ext2"]["shaft"] = _project(np.array([tip + .22 * inward]), frames[1][1])[0].tolist()
    outside = tmp_path / "outside"
    assert tools.reconstruct(tmp_path / "input", prior, outside, cylinder_pose_prompt=prompt)["state"] == "original"
    assert (outside / "scene.xml").read_bytes() == original.read_bytes()
    prompt["ext2"]["frame"] = 9
    with pytest.raises(ValueError, match="synchronized frame"):
        tools.reconstruct(tmp_path / "input", prior, tmp_path / "wrong-frame", cylinder_pose_prompt=prompt)
    assert not (tmp_path / "wrong-frame").exists()
    defaults.find("geom").attrib.update(contype="0", conaffinity="0")
    tree.write(original)
    with pytest.raises(ValueError, match="colliding cylinder"):
        tools.reconstruct(tmp_path / "input", prior, tmp_path / "visual", cylinder_pose_prompt=prompt)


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


@pytest.mark.parametrize("radii", [(0.01, 0.007), (0.007, 0.01)])
def test_both_resolved_sections_touch_the_support(radii):
    from openbeam_v2e.reconstruct._banded_tool import _rings, _supported_sections

    params = np.array([0.5, 0.2, 0.31, 0.0, 0.125, 0.23, *radii])
    assert not _supported_sections(params, [params.copy()])["shared_radius"]
    shapes, _ = _rings(params, -0.025)
    np.testing.assert_allclose([section[:, 2].min() for section in shapes], -0.025)
    uncertain = params.copy()
    uncertain[6:8] = radii[::-1]
    assert _supported_sections(params, [params.copy(), uncertain])["shared_radius"]
    assert params[6] == params[7] and params[3] == 0


def test_prompted_tool_reconstruction_through_public_entry(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    from openbeam_v2e.reconstruct import _banded_tool as banded

    prior = tmp_path / "prior"
    tree, _ = fixture(prior)
    tree.find("worldbody/body/geom").set("name", "support")
    scene = prior / "submission/scene.xml"
    tree.write(scene)
    original = scene.read_bytes()
    sections, ends = banded._rings([0.47, -0.01, 0.25, 0, 0.13, 0.24, 0.008, 0.008], 0.0)
    prompt, frames = {}, []
    for name, view in zip(("ext1", "ext2"), images()):
        image = np.full((462, 800, 3), 114, np.uint8)
        outline = {"crop_xywh": [290, 145, 210, 180]}
        for section, label, color in zip(sections, ("cap", "barrel"), ((26, 26, 26), (203, 206, 221))):
            points = np.rint(banded._project(section, view["P"])).astype(np.int32)
            hull = cv2.convexHull(points).reshape(-1, 2)
            cv2.fillConvexPoly(image, hull, color)
            outline[label] = (hull - (290, 145)).tolist()
        prompt[name] = outline
        frames.append((name, view["P"], view["camera"], (800, 462), [2, 9], [image, image.copy()]))
    monkeypatch.setattr(banded, "_video_frames", lambda folder, fractions: frames)
    out = tmp_path / "new"
    result = tools.reconstruct(tmp_path / "input", prior, out, banded_prompt=prompt)
    assert result["state"] == "revised" and result["passive"]["passed"]
    assert all(record["improves"] for record in result["comparison"])
    np.testing.assert_allclose(result["station_centers_m"], ends, atol=0.005)
    geoms = ET.parse(out / "scene.xml").findall("worldbody/body[@name='moved']/geom")
    assert [g.get("name") for g in geoms] == ["moved_cap", "moved_body"]
    assert all(g.get("density") == "520" and g.get("friction") == ".6 .004 .0002" for g in geoms)
    assert scene.read_bytes() == original
    prompt["ext1"]["crop_xywh"][0] = -1
    with pytest.raises(ValueError, match="Crop"):
        tools.reconstruct(tmp_path / "input", prior, tmp_path / "bad", banded_prompt=prompt)
    assert not (tmp_path / "bad").exists()


def test_leaning_marker_inside_observed_holder(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    from openbeam_v2e.reconstruct import _leaning_tool as lean

    prior = tmp_path / "prior"
    tree, _ = fixture(prior, source=True)
    table = tree.find("worldbody/body")
    table.set("name", "target")
    support = table.find("geom")
    support.set("name", "support")
    table.set("pos", support.attrib.pop("pos"))
    original = prior / "submission/scene.xml"
    tree.write(original)

    mug = np.array([0.51, 0.04, 0.006, 0.045, 0.049, 0.077])
    ends, overflow = lean._posture([0.3, 0.80, 0, 0.116, 0.0075], mug)
    assert overflow < 0
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    circle = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(len(angles))))
    rim = mug[:3] + [0, 0, mug[5]] + mug[3] * circle
    base = mug[:3] + mug[4] * circle
    landmarks = {
        "marker": np.vstack((ends[1], 0.3 * ends[0] + 0.7 * ends[1])),
        "rim": rim,
        "base": base,
        "deposited": np.array([[0.42, -0.08, 0.0135], [0.536, -0.08, 0.0135]]),
    }
    frames, prompt = [], {}
    rng = np.random.default_rng(42)
    for name, view in zip(("ext1", "ext2"), images()):
        # Textured pixels provide trackable stationary features in the held frame.
        image = rng.integers(0, 255, (462, 800, 3), np.uint8)
        prompt[name] = {k: lean._project(pts, view["P"]).tolist() for k, pts in landmarks.items()}
        frames.append((name, view["P"], view["camera"], (800, 462), [0, 2, 25], [image] * 3))
    monkeypatch.setattr(lean, "_video_frames", lambda folder, fractions: frames)
    inputs = tmp_path / "input"
    result = tools.reconstruct(inputs, prior, tmp_path / "revised", leaning_prompt=prompt)
    assert result["state"] == "revised"
    assert result["aperture"]["passed"] and result["passive"]["passed"]
    np.testing.assert_allclose(result["endpoints_m"], ends, atol=0.002)
    assert all(c["improves"] for c in result["comparison"])

    candidate = ET.parse(tmp_path / "revised/scene.xml")
    holder = candidate.find("worldbody/body[@name='source']")
    moved = candidate.find("worldbody/body[@name='moved']")
    with pytest.raises(ValueError, match="rolling coefficients"):
        lean._enable_rolling(holder, moved)
    assert "condim" not in moved.find("geom").attrib
    for geom in holder.findall("geom"):
        geom.set("friction", ".6 .004 .0002")
    lean._enable_rolling(holder, moved)
    candidate.write(tmp_path / "rolling.xml")
    check = lean._rest(tmp_path / "rolling.xml")
    assert check["contact_dimensions"] == [6] and check["passed"]
    assert moved.find("geom").get("friction") == ".6 .004 .0002"

    # Reconstruct the hidden end when neither final image shows the full rod.
    airborne = {"airborne_fractions": [0.4, 0.6]}
    tail = np.vstack((landmarks["marker"][1], ends[0]))
    for camera, projection, *_ in frames:
        visible = prompt[camera].copy()
        visible["deposited_anchors"] = visible.pop("deposited")
        visible["trailing"] = [
            lean._project(tail + offset, projection).tolist()
            for offset in ([0, 0, 0.095], [0.02, -0.01, 0.11])
        ]
        airborne[camera] = visible
    result = tools.reconstruct(inputs, prior, tmp_path / "airborne", leaning_prompt=airborne)
    assert result["state"] == "revised"
    assert result["observed_support_m"] == pytest.approx(mug[2])
    np.testing.assert_allclose(result["airborne_lengths_m"], [0.116, 0.116], atol=0.001)
    airborne["ext2"]["trailing"][0][0][0] += 24
    result = tools.reconstruct(inputs, prior, tmp_path / "inconsistent", leaning_prompt=airborne)
    assert result["state"] == "original"
    assert result["airborne_error_px"] > 3
    assert (tmp_path / "inconsistent/scene.xml").read_bytes() == original.read_bytes()
    airborne["airborne_fractions"] = [0.4, 0.4]
    with pytest.raises(ValueError, match="distinct airborne"):
        tools.reconstruct(inputs, prior, tmp_path / "repeated", leaning_prompt=airborne)

    # An untrackable camera cannot independently confirm the initial pose.
    frames[1][-1][1] = np.zeros_like(image)
    result = tools.reconstruct(inputs, prior, tmp_path / "uncertain", leaning_prompt=prompt)
    assert result["state"] == "original"
    assert (tmp_path / "uncertain/scene.xml").read_bytes() == original.read_bytes()
    with pytest.raises(ValueError, match="one starting support"):
        tools.reconstruct(inputs, prior, tmp_path / "conflicting", banded_prompt={}, leaning_prompt=prompt)


def test_level_rod_preserves_endpoint_identity_while_settling(tmp_path):
    pytest.importorskip("mujoco")
    from openbeam_v2e.reconstruct._leaning_tool import _rest

    scene = tmp_path / "inclined.xml"
    scene.write_text(
        '<mujoco><compiler angle="radian"/><worldbody>'
        '<geom name="source_base" type="box" size=".16 .16 .01" pos="0 0 -.01" euler="0 .01 0"/>'
        '<body name="moved" pos="0 0 .008"><freejoint/>'
        '<geom type="cylinder" name="moved_body" size=".007" fromto="-.06 0 -.00005 .06 0 .00005"/>'
        '</body></worldbody></mujoco>'
    )
    check = _rest(scene)
    heel, tip = check["endpoints_m"]
    assert heel[0] < tip[0] and heel[2] > tip[2]
    assert check["passed"] and check["drift_m"] < 0.003


def test_shallow_bowl_uses_deposited_height_and_third_station(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    from openbeam_v2e.reconstruct import _leaning_tool as lean

    prior = tmp_path / "prior"
    tree, _ = fixture(prior, source=True)
    table = tree.find("worldbody/body")
    table.set("name", "target")
    table.find("geom").set("name", "support")
    table.set("pos", table.find("geom").attrib.pop("pos"))
    tree.write(prior / "submission/scene.xml")
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rim = np.column_stack((0.52 + 0.095 * np.cos(angles), 0.04 + 0.095 * np.sin(angles), [0.052] * len(angles)))
    initial = np.array([[0.46, 0.04, 0.023], [0.50, 0.04, 0.023], [0.58, 0.04, 0.023]])
    radius = 0.007
    deposited = initial - [0.03, 0.16, 0.023 - radius]
    rng = np.random.default_rng(7)
    prompt, frames = {"holder": "shallow", "radius_m": radius}, []
    for name, view in zip(("ext1", "ext2"), images()):
        image = rng.integers(0, 255, (462, 800, 3), np.uint8)
        p = view["P"]
        normal = np.cross(initial[2] - initial[0], initial[1] - view["camera"])
        chord = lean._project(initial[1] + np.array([-radius, radius])[:, None] * normal / np.linalg.norm(normal), p)
        prompt[name] = {
            "width_px": float(np.linalg.norm(chord[0] - chord[1])),
            "initial": lean._project(initial, p).tolist(),
            "rim": lean._project(rim, p).tolist(),
            "deposited": lean._project(deposited, p).tolist(),
        }
        frames.append((name, p, view["camera"], (800, 462), [0, 2, 25], [image] * 3))
    monkeypatch.setattr(lean, "_video_frames", lambda inputs, fractions: frames)
    prompt["ext2"]["initial"][2] = None
    report = tools.reconstruct(tmp_path / "input", prior, tmp_path / "bowl", leaning_prompt=prompt)
    assert report["state"] == "revised" and report["passive"]["passed"] and report["aperture"]["passed"]
    assert report["tabletop_m"] == pytest.approx(0.0, abs=0.001)
    assert report["foot_height_m"] + report["wall_prior_m"] == pytest.approx(0.016, abs=0.001)
    np.testing.assert_allclose(report["initial_m"], initial, atol=0.001)

    # Supply independent silhouettes for a table 5 mm above the centerline
    # estimate. The true cylinder outlines constrain the relative elevation.
    details, pairs = {}, []
    for name, p, eye, size, _, _ in frames:
        details[name] = {}
        photos = []
        for label, stations in (("initial", initial), ("deposited", deposited + [0, 0, 0.005])):
            photo, guides = cylinder_guides(p, stations, radius)
            details[name][label] = guides
            photos.append(photo)
        pairs.append((name, p, eye, size, [2, 97, 12, 99], photos + photos))
    monkeypatch.setattr(lean, "_video_frames", lambda inputs, times, **kw: frames if len(times) == 3 else pairs)
    prompt["support_profile"] = details
    result = tools.reconstruct(tmp_path / "input", prior, tmp_path / "profile", leaning_prompt=prompt)
    assert result["support_profile"]["accepted"]
    assert result["support_profile"]["gap_m"] == pytest.approx(0.011, abs=0.001)
    assert result["tabletop_m"] == pytest.approx(0.005, abs=0.001)
    assert result["passive"]["passed"] and result["aperture"]["passed"]
    assert result["support_profile"]["rest_change_m"] < 1e-6
    details["ext2"]["deposited"] = {}
    unknown = tools.reconstruct(tmp_path / "input", prior, tmp_path / "unknown", leaning_prompt=prompt)
    assert not unknown["support_profile"]["accepted"]
    assert (tmp_path / "unknown/scene.xml").read_bytes() == (tmp_path / "bowl/scene.xml").read_bytes()
    prompt["ext1"]["deposited"][0] = None
    with pytest.raises(ValueError, match="one common time"):
        tools.reconstruct(tmp_path / "input", prior, tmp_path / "absent", leaning_prompt=prompt)
    assert not (tmp_path / "absent").exists()


def cylinder_guides(p, stations, radius):
    """Render a horizontal cylinder by projecting dense rings on its end faces."""
    import cv2

    angle = np.arange(512) * (2 * np.pi / 512)
    radial = radius * np.column_stack((np.zeros_like(angle), np.cos(angle), np.sin(angle)))
    points = stations[[0, 2], None, :] + radial[None, :, :]
    raw = points @ p[:, :3].T + p[:, 3]
    ends = raw[:, :, :2] / raw[:, :, 2, None]
    hull = cv2.convexHull(np.rint((ends.reshape(-1, 2) + 0.5) * 4 - 0.5).astype(np.int32))
    image = np.full((4 * 462, 4 * 800), 200, np.uint8)
    cv2.fillConvexPoly(image, hull, 44)
    photo = cv2.resize(image, (800, 462), interpolation=cv2.INTER_AREA)
    dx, dy = ends[1].mean(0) - ends[0].mean(0)
    hints = {
        "tip": ends[0, np.argmin(ends[0] @ [dx, dy])].tolist(),
        "heel": ends[1, np.argmax(ends[1] @ [dx, dy])].tolist(),
    }
    for key, bound in (("upper", np.argmin), ("lower", np.argmax)):
        a, b = [cap[bound(cap @ [-dy, dx])] for cap in ends]
        hints[key] = [list(a * 0.8 + b * 0.2), list(a * 0.2 + b * 0.8)]
    return cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR), hints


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
