# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Two-view placement of a demo submission's objects and the opt-in release-surface fill.

The scene is synthetic: two calibrated cameras look at a small tabletop, masks are the projected
outlines of known boxes, and the MJCF is written here. One further test replays recorded
decisions of the prototype when `V2E_DEMO_PLACEMENT_FIXTURES` names their folder.
"""

import json
import os
import runpy
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from openbeam_v2e.reconstruct import demo_placement as placement
from openbeam_v2e.reconstruct.video import write_png

SIZE = (640, 480)
SIGNS = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
MOVED, TARGET = np.array([0.40, -0.05]), np.array([0.62, 0.12])  # where the baseline has the two bodies
MOVED_HALF = (0.02, 0.015)
BOWL = "Put the block in the bowl"
FIXTURES = os.environ.get("V2E_DEMO_PLACEMENT_FIXTURES")


def look_at(position, focus, focal=700.0):
    """A camera at `position` whose optical axis passes through `focus` (x right, y down, z forward)."""
    position = np.asarray(position, dtype=float)
    forward = np.asarray(focus, dtype=float) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
    pose[:3, 3] = position
    return {"fx": focal, "fy": focal, "cx": SIZE[0] / 2 - 0.5, "cy": SIZE[1] / 2 - 0.5,
            "width": SIZE[0], "height": SIZE[1], "pose_camera_to_base": pose.tolist()}


CAMERAS = {"ext1": look_at((0.5, -0.9, 0.6), (0.5, 0.0, 0.0)), "ext2": look_at((1.3, 0.3, 0.7), (0.5, 0.0, 0.0))}


def silhouette(view, centre, half):
    """The outline of an axis-aligned box as one camera sees it."""
    camera = CAMERAS[view]
    pose = np.array(camera["pose_camera_to_base"])
    local = (np.asarray(centre) + SIGNS * np.asarray(half) - pose[:3, 3]) @ pose[:3, :3]
    pixels = np.column_stack([camera["fx"] * local[:, 0] / local[:, 2] + camera["cx"],
                              camera["fy"] * local[:, 1] / local[:, 2] + camera["cy"]])
    edges = ConvexHull(pixels).equations
    columns, rows = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    return (columns[..., None] * edges[:, 0] + rows[..., None] * edges[:, 1] + edges[:, 2] <= 0).all(axis=-1)


def masks_at(moved=(0.0, 0.0), target=(0.0, 0.0), *, moved_half_z=0.012, target_half=(0.06, 0.06), target_height=0.08):
    """First-frame masks of the two boxes, each displaced horizontally from where the baseline has it."""
    masks = {}
    for view in placement.VIEWS:
        masks[f"{view}/moved"] = silhouette(view, [*(MOVED + moved), 0.004 + moved_half_z], [*MOVED_HALF, moved_half_z])
        masks[f"{view}/target"] = silhouette(view, [*(TARGET + target), target_height / 2], [*target_half, target_height / 2])
    return masks


def write_inputs(folder, instruction=BOWL):
    folder.mkdir()
    (folder / "cameras.json").write_text(json.dumps(CAMERAS))
    (folder / "instruction.txt").write_text(instruction + "\n")
    return folder


def write_baseline(folder, *, moved_half_z=0.012, target_half=(0.06, 0.06), target_height=0.08, floor_top=0.006,
                   target_yaw=0.0, extra="", newline="\n", moved_in_frame=False, target="target",
                   labels=("the red block", "A white bowl")):
    """A table, a tray with the moved box on it, and an open box of four walls and an optional floor."""
    (folder / "assets").mkdir(parents=True)
    write_png(folder / "assets/table.png", np.full((8, 8, 3), 170, dtype=np.uint8))
    (folder / "README.md").write_text("Synthetic tabletop.\n")
    (folder / "objects.json").write_text(json.dumps({"objects": [
        {"id": "table", "label": "table"}, {"id": "moved", "label": labels[0]}, {"id": "target", "label": labels[1]}]}))
    hx, hy = target_half
    z, t = target_height / 2, 0.002
    walls = "".join(f'<geom type="box" size="{sx} {sy} {z}" pos="{px} {py} {z}"/>' for sx, sy, px, py in (
        (t, hy, hx - t, 0), (t, hy, t - hx, 0), (hx, t, 0, hy - t), (hx, t, 0, t - hy)))
    floor = f'<geom type="box" size="{hx} {hy} {floor_top / 2}" pos="0 0 {floor_top / 2}"/>' if floor_top else ""
    moved = (f'<body name="moved" pos="{MOVED[0]} {MOVED[1]} {0.004 + moved_half_z}"><freejoint/>'
             f'<geom type="box" size="{MOVED_HALF[0]} {MOVED_HALF[1]} {moved_half_z}"/></body>')
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<!-- synthetic tabletop written by the test -->",
        '<mujoco model="synthetic tabletop">',
        '  <compiler angle="radian"/>',
        '  <asset><texture name="wood" type="2d" file="assets/table.png"/><material name="top" texture="wood"/></asset>',
        "  <worldbody>",
        "    <!-- the support keeps its name -->",
        '    <body name="table" pos="0.5 0 -0.01"><geom name="support" type="box" size="0.25 0.25 0.01" material="top"/></body>',
        f'    <body name="tray" pos="{MOVED[0]} {MOVED[1]} 0.002"><geom type="box" size="0.06 0.05 0.002"/></body>',
        f"    <frame>{moved}</frame>" if moved_in_frame else f"    {moved}",
        f'    <body name="{target}" pos="{TARGET[0]} {TARGET[1]} 0" euler="0 0 {target_yaw}">{floor}{walls}</body>',
        f"    {extra}",
        "  </worldbody>",
        "</mujoco>",
        "",
    ]
    (folder / "scene.xml").write_bytes(newline.join(lines).encode())
    return folder


def run(tmp_path, masks, *, instruction=BOWL, fill=False, **scene):
    inputs = write_inputs(tmp_path / "input", instruction)
    baseline = write_baseline(tmp_path / "baseline", **scene)
    evidence = placement.reconstruct(inputs, baseline, tmp_path / "output", masks=masks, fill_release_surface=fill)
    return evidence, baseline, tmp_path / "output"


def positions(folder):
    return {body.get("name"): body.get("pos").split() for body in ET.parse(folder / "scene.xml").iter("body")}


def vector(element, key):
    return np.array(element.get(key).split(), dtype=float)


def files(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


def assert_only_the_scene_was_edited(baseline, output, *, edited):
    before, after = files(baseline), files(output)
    evidence = after.pop(placement.EVIDENCE_FILE)
    assert json.loads(evidence)["schema"] == placement.SCHEMA == "v2e.demo-placement/1"
    assert set(before) == set(after)
    assert [name for name in before if before[name] != after[name]] == (["scene.xml"] if edited else [])


def fill_geom(mujoco, output):
    """World bounds of the fill box, and the model it is in."""
    model = mujoco.MjModel.from_xml_path(str(output / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    geom = model.geom(placement.FILL_GEOM).id
    corners = data.geom_xpos[geom] + (SIGNS * model.geom_size[geom]) @ data.geom_xmat[geom].reshape(3, 3).T
    return corners.min(axis=0), corners.max(axis=0), model, geom


# ---------------------------------------------------------------- measurement, without OpenCV or MuJoCo

def test_rays_meet_at_the_midpoint_of_their_closest_approach():
    point = np.array([0.4, -0.1, 0.05])
    origins = [np.array(camera["pose_camera_to_base"])[:3, 3] for camera in CAMERAS.values()]
    met, gap = placement.closest_approach(origins[0], point - origins[0], origins[1], 3 * (point - origins[1]))
    np.testing.assert_allclose(met, point, atol=1e-12)
    assert gap < 1e-12
    met, gap = placement.closest_approach([0, 0, 0], [1, 0, 0], [0.2, -1, 0.03], [0, 2, 0])
    np.testing.assert_allclose(met, [0.2, 0, 0.015], atol=1e-12)
    assert gap == pytest.approx(0.03)
    assert placement.closest_approach([0, 0, 0], [1, 0, 0], [0, 1, 0], [-2, 0, 0]) is None


def test_mask_centre_is_that_of_the_largest_eight_connected_component():
    mask = np.zeros((20, 30), dtype=bool)
    mask[2:5, 3:6] = True  # nine pixels
    mask[10:14, 10:14] = True
    mask[14, 14] = mask[15, 15] = True  # joined to the square only through corners
    centre, area = placement.mask_centre(mask)
    assert area == 18
    np.testing.assert_allclose(centre, [(16 * 11.5 + 14 + 15) / 18] * 2)
    assert placement.mask_centre(np.zeros((4, 4), dtype=bool)) is None


def test_consistent_masks_give_the_box_centre_within_a_millimetre(tmp_path):
    cameras = placement.read_cameras(write_inputs(tmp_path / "input"))
    # Perspective draws an outline's centre toward the camera by about the square of the object's size
    # over its distance: under a millimetre for a 60 mm box a metre away, 2.5 mm for the 120 mm one.
    for centre, half, limit in (([0.43, -0.02, 0.016], [0.02, 0.015, 0.012], 1e-3),
                                ([0.62, 0.12, 0.02], [0.03, 0.03, 0.02], 1e-3),
                                ([0.62, 0.12, 0.04], [0.06, 0.06, 0.04], 3e-3)):
        masks = {view: silhouette(view, centre, half) for view in placement.VIEWS}
        measured = placement.measure_centre(cameras, masks)
        assert np.linalg.norm(np.array(measured["centre_m"]) - centre) < limit
        assert measured["ray_gap_m"] < 1e-3
        assert measured["mask_px"] == measured["component_px"] == {view: int(masks[view].sum()) for view in masks}
        assert all(len(measured["pixel_centre"][view]) == 2 for view in masks)


def test_placement_decision_names_each_reason_to_keep_the_baseline():
    bounds = {"min": [0.38, -0.065, 0.004], "max": [0.42, -0.035, 0.028]}

    def decide(offset, *, gap=0.004, role="moved", box=bounds, seen=True):
        measured = {"pixel_centre": {"ext1": [1.0, 2.0], "ext2": [3.0, 4.0] if seen else None},
                    "centre_m": [0.40 + offset, -0.05, 0.02] if seen else None, "ray_gap_m": gap if seen else None}
        return placement.placement_decision(measured, box, role=role)

    assert decide(0.05, seen=False) == {"offset_m": None, "move_m": None, "kept": "mask missing in a view"}
    assert decide(0.05, gap=0.0201)["kept"] == "views disagree"
    assert decide(0.0249)["kept"] == "already there"
    assert decide(0.2001)["kept"] == "too far"
    moved = decide(0.05, gap=0.02)
    assert moved["kept"] is None and moved["offset_m"] == pytest.approx(0.05)
    np.testing.assert_allclose(moved["move_m"], [0.05, 0.0, 0.0], atol=1e-12)
    wide = {"min": [0.1, -0.065, 0.0], "max": [0.701, -0.035, 0.02]}
    assert decide(0.05, role="target", box=wide)["kept"] == "target is a large surface"
    assert decide(0.05, role="moved", box=wide)["kept"] is None  # the limit is for the target only


def test_companions_are_the_small_bodies_under_the_moved_object_except_the_table():
    def box(x0, x1, y0=-0.2, y1=0.2):
        return {"min": [x0, y0, 0.0], "max": [x1, y1, 0.01]}

    bounds = {"moved": box(0.38, 0.42), "target": box(0.3, 0.5), "table": box(0.2, 0.7), "tray": box(0.3, 0.5),
              "counter": box(0.0, 0.61), "plate": box(0.41, 0.6), "shelf": box(0.3, 0.5, 0.1, 0.3)}
    assert placement.companion_bodies(bounds) == ["tray"]


def test_fill_decision_checks_every_condition_and_sizes_the_box():
    moved = {"min": [0.0, 0.0, 0.004], "max": [0.04, 0.03, 0.028]}
    target = {"min": [0.56, 0.06, 0.0], "max": [0.68, 0.20, 0.08]}

    def reason(instruction=BOWL, moved_top=0.028, box=target, depth=0.074):
        return placement.release_surface_fill(instruction, {**moved, "max": [0.04, 0.03, moved_top]}, box, depth)[1]

    box, why = placement.release_surface_fill(BOWL, moved, target, 0.074)
    assert why is None
    np.testing.assert_allclose(box["centre_m"], [0.62, 0.13, 0.03])
    np.testing.assert_allclose(box["half_size_m"], [0.85 * 0.06, 0.85 * 0.07, 0.03])
    assert reason("Place the block INTO the bowl") is None and reason("Drop it inside the bowl") is None
    assert reason("Put the block on the tin") == "instruction has no in, into or inside"
    assert reason("Put the block in front of the bowl") is None  # the word test is literal
    assert reason(moved_top=0.0495) == "moved object is too tall"
    assert reason(moved_top=0.0485) is None
    assert reason(box={"min": [0.0, 0.0, 0.0], "max": [0.601, 0.2, 0.08]}) == "target is a large surface"
    assert reason(box={"min": [0.56, 0.06, 0.0], "max": [0.68, 0.20, 0.141]}) == "target is taller than it is wide"
    assert reason(depth=None) == "no collider surface under the centre"
    assert reason(depth=0.030) == "surface under the centre is already near the top"
    assert reason(depth=0.0301) is None
    thin = {"min": [0.56, 0.06, 0.0], "max": [0.68, 0.20, 0.0239]}
    assert reason(box=thin, depth=0.05) == "fill would be too thin"
    assert reason(box={**thin, "max": [0.68, 0.20, 0.0241]}, depth=0.05) is None


def test_detector_prompts_drop_the_leading_article():
    assert placement.clean_label("The  Red block ") == "red block"
    assert placement.clean_label("one a cup") == "cup"
    assert placement.clean_label("inside the white bowl") == "inside the white bowl"
    assert placement.clean_label(None) == ""


# ---------------------------------------------------------------- the step on a MuJoCo submission

@pytest.fixture
def mujoco():
    return pytest.importorskip("mujoco")


def test_moved_body_and_what_it_rests_on_go_to_the_measured_centre(tmp_path, mujoco):
    counter = '<body name="counter" pos="0.5 0 -0.03"><geom type="box" size="0.35 0.3 0.005"/></body>'
    evidence, baseline, output = run(tmp_path, masks_at(moved=(0.04, 0.03)), extra=counter)
    before, after = positions(baseline), positions(output)
    shift = {name: np.array(after[name][:2], dtype=float) - np.array(before[name][:2], dtype=float) for name in before}
    assert np.linalg.norm(shift["moved"] - [0.04, 0.03]) < 1e-3
    np.testing.assert_array_equal(shift["tray"], shift["moved"])
    assert after["table"] == before["table"]  # under the object and small enough, but never carried along
    assert after["counter"] == before["counter"] and after["target"] == before["target"]
    assert {name: after[name][2] for name in after} == {name: before[name][2] for name in before}  # z as written

    moved = evidence["objects"]["moved"]
    assert evidence["state"] == "revised" and evidence["changes"] == ["placement"]
    assert moved["kept"] is None and moved["ray_gap_m"] < 1e-3 and min(moved["mask_px"].values()) > 100
    np.testing.assert_allclose(moved["move_m"], [*shift["moved"], 0.0], atol=1e-7)
    np.testing.assert_allclose(moved["bounds_m"]["min"], [0.38, -0.065, 0.004], atol=1e-9)
    np.testing.assert_allclose(moved["bounds_m"]["max"], [0.42, -0.035, 0.028], atol=1e-9)
    assert list(evidence["companions"]) == ["tray"] and evidence["companions"]["tray"]["move_m"] == moved["move_m"]
    assert evidence["objects"]["target"]["kept"] == "already there"
    assert evidence["release_surface_fill"] == {"requested": False, "applied": False, "reason": "not requested"}
    assert evidence["masks"] == {"source": "supplied"}
    assert json.loads((output / placement.EVIDENCE_FILE).read_text()) == evidence
    assert_only_the_scene_was_edited(baseline, output, edited=True)

    scene = (output / "scene.xml").read_bytes()
    original = (baseline / "scene.xml").read_bytes()
    assert scene.startswith(original[: original.index(b"<mujoco")]) and scene.endswith(b"</mujoco>\n")
    assert b"<!-- the support keeps its name -->" in scene
    model = mujoco.MjModel.from_xml_path(str(output / "scene.xml"))  # the texture is still found beside it
    for name in ("moved", "target"):
        body = model.body(name).id
        assert model.body_parentid[body] == 0 and not (model.body_parentid == body).any()
    assert model.ntex == 1 and model.ngeom == mujoco.MjModel.from_xml_path(str(baseline / "scene.xml")).ngeom


def test_target_goes_to_its_own_measured_centre_and_takes_nothing_along(tmp_path, mujoco):
    evidence, baseline, output = run(tmp_path, masks_at(target=(-0.03, 0.04)), newline="\r\n")
    before, after = positions(baseline), positions(output)
    shift = np.array(after["target"][:2], dtype=float) - np.array(before["target"][:2], dtype=float)
    assert np.linalg.norm(shift - [-0.03, 0.04]) < 3e-3  # the outline centre of a 120 mm box, see above
    assert after["target"][2] == before["target"][2]
    measured = np.array(evidence["objects"]["target"]["centre_m"][:2])
    np.testing.assert_allclose(TARGET + shift, measured, atol=1e-7)  # the bounds centre lands on the measurement
    assert {name: after[name] for name in ("moved", "tray", "table")} == {name: before[name] for name in ("moved", "tray", "table")}
    assert evidence["objects"]["moved"]["kept"] == "already there" and evidence["companions"] == {}
    scene = (output / "scene.xml").read_bytes()
    assert scene.count(b"\n") == scene.count(b"\r\n") == (baseline / "scene.xml").read_bytes().count(b"\r\n")


def disagreeing():
    """The moved box seen 50 mm away by both cameras, and 60 mm further off the epipolar plane by the second."""
    point = np.array([*(MOVED + (0.05, 0.0)), 0.016])
    origins = [np.array(camera["pose_camera_to_base"])[:3, 3] for camera in CAMERAS.values()]
    normal = np.cross(point - origins[0], point - origins[1])
    masks = masks_at()
    masks["ext1/moved"] = silhouette("ext1", point, [*MOVED_HALF, 0.012])
    masks["ext2/moved"] = silhouette("ext2", point + 0.06 * normal / np.linalg.norm(normal), [*MOVED_HALF, 0.012])
    return masks


def without(masks, key):
    return {name: mask for name, mask in masks.items() if name != key}


@pytest.mark.parametrize("masks, reason", [
    (lambda: without(masks_at(moved=(0.05, 0.0)), "ext2/moved"), "mask missing in a view"),
    (lambda: {**masks_at(moved=(0.05, 0.0)), "ext1/moved": np.zeros(SIZE[::-1], dtype=bool)}, "mask missing in a view"),
    (disagreeing, "views disagree"),
    (lambda: masks_at(moved=(0.012, 0.01)), "already there"),
    (lambda: masks_at(moved=(0.25, 0.0)), "too far"),
], ids=["missing mask", "empty mask", "views disagree", "already there", "too far"])
def test_baseline_is_kept_with_the_reason_and_identical_bytes(tmp_path, mujoco, masks, reason):
    evidence, baseline, output = run(tmp_path, masks())
    moved = evidence["objects"]["moved"]
    assert moved["kept"] == reason and moved["move_m"] is None
    if moved["ray_gap_m"] is not None:
        assert (moved["ray_gap_m"] > 0.02) == (reason == "views disagree")
    assert evidence["state"] == "original" and evidence["changes"] == [] and evidence["companions"] == {}
    assert (output / "scene.xml").read_bytes() == (baseline / "scene.xml").read_bytes()
    assert_only_the_scene_was_edited(baseline, output, edited=False)


def test_large_target_is_kept_where_the_baseline_has_it(tmp_path, mujoco):
    wide = {"target_half": (0.31, 0.2)}
    evidence, baseline, output = run(tmp_path, masks_at(target=(0.05, 0.0), **wide), **wide)
    target = evidence["objects"]["target"]
    assert target["kept"] == "target is a large surface" and target["ray_gap_m"] < 0.02
    assert (output / "scene.xml").read_bytes() == (baseline / "scene.xml").read_bytes()


def test_fill_needs_the_flag(tmp_path, mujoco):
    evidence, baseline, output = run(tmp_path, masks_at())
    assert evidence["release_surface_fill"]["applied"] is False
    assert (output / "scene.xml").read_bytes() == (baseline / "scene.xml").read_bytes()


@pytest.mark.parametrize("yaw", [0.0, 0.5])
def test_fill_reaches_twenty_millimetres_below_the_top_inside_the_outline(tmp_path, mujoco, yaw):
    evidence, baseline, output = run(tmp_path, masks_at(), fill=True, target_yaw=yaw)
    fill = evidence["release_surface_fill"]
    assert evidence["changes"] == ["release_surface_fill"] and fill["applied"] and fill["reason"] is None
    assert fill["depth_below_top_m"] == pytest.approx(0.074)
    reach = 0.06 * (abs(np.cos(yaw)) + abs(np.sin(yaw)))  # half the bounds of the turned square
    low, high, model, geom = fill_geom(mujoco, output)
    np.testing.assert_allclose(low, [*(TARGET - 0.85 * reach), 0.0], atol=1e-6)
    np.testing.assert_allclose(high, [*(TARGET + 0.85 * reach), 0.08 - 0.02], atol=1e-6)
    np.testing.assert_allclose(fill["target_bounds_m"]["max"], [*(TARGET + reach), 0.08], atol=1e-9)
    assert (low[:2] > fill["target_bounds_m"]["min"][:2]).all() and (high[:2] < fill["target_bounds_m"]["max"][:2]).all()
    np.testing.assert_allclose(fill["box_m"]["centre_m"], (low + high) / 2, atol=1e-6)
    assert model.body(int(model.geom_bodyid[geom])).name == "target"
    assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX and not model.geom_rgba[geom].any()
    assert model.geom_contype[geom] == model.geom_conaffinity[geom] == 1
    original = mujoco.MjModel.from_xml_path(str(baseline / "scene.xml"))
    assert model.ngeom == original.ngeom + 1
    np.testing.assert_array_equal(model.body_mass, original.body_mass)  # the fill weighs nothing
    element = ET.parse(output / "scene.xml").find(f".//geom[@name='{placement.FILL_GEOM}']")
    assert (element.get("rgba"), element.get("mass")) == ("0 0 0 0", "0")
    np.testing.assert_allclose(vector(element, "pos"), [0.0, 0.0, 0.03], atol=1e-6)  # in the target's own frame
    assert_only_the_scene_was_edited(baseline, output, edited=True)
    assert placement.reconstruct(tmp_path / "input", output, tmp_path / "again", masks=masks_at(),
                                 fill_release_surface=True)["release_surface_fill"]["reason"] == (
        "surface under the centre is already near the top")


@pytest.mark.parametrize("instruction, scene, reason", [
    ("Put the block on the bowl", {}, "instruction has no in, into or inside"),
    (BOWL, {"moved_half_z": 0.025}, "moved object is too tall"),
    (BOWL, {"target_half": (0.31, 0.2)}, "target is a large surface"),
    (BOWL, {"target_height": 0.15}, "target is taller than it is wide"),
    (BOWL, {"floor_top": 0.055}, "surface under the centre is already near the top"),
    (BOWL, {"floor_top": 0.0}, "no collider surface under the centre"),
], ids=["not inside", "tall object", "large target", "tall target", "shallow", "no floor"])
def test_fill_is_left_out_when_one_condition_fails(tmp_path, mujoco, instruction, scene, reason):
    shape = {key: scene[key] for key in scene if key != "floor_top"}
    evidence, baseline, output = run(tmp_path, masks_at(**shape), instruction=instruction, fill=True, **scene)
    fill = evidence["release_surface_fill"]
    assert (fill["requested"], fill["applied"], fill["reason"]) == (True, False, reason)
    assert "geom" not in fill and evidence["state"] == "original"
    assert (output / "scene.xml").read_bytes() == (baseline / "scene.xml").read_bytes()


def test_fill_follows_a_target_that_was_placed_first(tmp_path, mujoco):
    evidence, _, output = run(tmp_path, masks_at(moved=(0.04, 0.03), target=(-0.03, 0.04)), fill=True)
    assert evidence["changes"] == ["placement", "release_surface_fill"]
    shift = np.array(evidence["objects"]["target"]["move_m"][:2])
    assert np.linalg.norm(shift - [-0.03, 0.04]) < 3e-3 and list(evidence["companions"]) == ["tray"]
    low, high, _, _ = fill_geom(mujoco, output)
    np.testing.assert_allclose((low + high) / 2, [*(TARGET + shift), 0.03], atol=1e-6)
    np.testing.assert_allclose(high - low, [0.85 * 0.12, 0.85 * 0.12, 0.06], atol=1e-6)


@pytest.mark.parametrize("masks, scene, error", [
    (lambda: {"ext1/moved": np.zeros((48, 64), dtype=bool)}, {}, "shape"),
    (masks_at, {"target": "bowl"}, "top-level body named target"),
    (lambda: masks_at(moved=(0.04, 0.03)), {"moved_in_frame": True}, "directly under worldbody"),
], ids=["mask of another size", "no target body", "body that cannot be shifted"])
def test_failure_leaves_no_output_and_no_scratch(tmp_path, mujoco, masks, scene, error):
    with pytest.raises(ValueError, match=error):
        run(tmp_path, masks(), **scene)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["baseline", "input"]


def test_output_must_be_a_new_folder_outside_the_sources(tmp_path, mujoco):
    _, baseline, output = run(tmp_path, masks_at())
    with pytest.raises(FileExistsError):
        placement.reconstruct(tmp_path / "input", baseline, output, masks=masks_at())
    with pytest.raises(ValueError, match="outside"):
        placement.reconstruct(tmp_path / "input", baseline, baseline / "nested", masks=masks_at())
    (tmp_path / "input/cameras.json").write_text(json.dumps({"ext1": CAMERAS["ext1"]}))
    with pytest.raises(ValueError, match="ext2"):
        placement.reconstruct(tmp_path / "input", baseline, tmp_path / "other", masks=masks_at())
    assert not (tmp_path / "other").exists()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # runpy runs a module that is already imported
def test_command_reads_a_mask_archive_and_prints_the_evidence(tmp_path, mujoco, monkeypatch, capsys):
    inputs, baseline = write_inputs(tmp_path / "input"), write_baseline(tmp_path / "baseline")
    np.savez_compressed(tmp_path / "masks.npz", unused=np.ones(3), **masks_at(moved=(0.04, 0.03)))
    monkeypatch.setattr(sys, "argv", ["demo_placement", str(inputs), str(baseline), str(tmp_path / "output"),
                                      "--masks", str(tmp_path / "masks.npz"), "--fill-release-surface"])
    runpy.run_module("openbeam_v2e.reconstruct.demo_placement", run_name="__main__")
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads((tmp_path / "output" / placement.EVIDENCE_FILE).read_text())
    assert printed["changes"] == ["placement", "release_surface_fill"]
    assert printed["masks"]["source"] == "file" and printed["masks"]["file"] == "masks.npz"
    assert len(printed["masks"]["sha256"]) == 64


# ---------------------------------------------------------------- masks from the perception registry

def box_of(mask):
    rows, columns = np.nonzero(mask)
    return float(columns.min()), float(rows.min()), float(columns.max() + 1), float(rows.max() + 1)


def view_of(image):
    assert image.shape == (SIZE[1], SIZE[0], 3) and image.dtype == np.uint8
    return "ext1" if image.mean() < 128 else "ext2"  # the two videos are a dark and a light grey


@pytest.mark.parametrize("target_label, looked_for", [("A white bowl", ["red block", "white bowl"]), ("the table", ["red block"])])
def test_masks_come_from_the_registered_detector_and_segmenter(tmp_path, mujoco, target_label, looked_for):
    cv2 = pytest.importorskip("cv2")
    from openbeam_v2e.perception import registry
    from openbeam_v2e.perception.interfaces import Detector, Segmenter
    from openbeam_v2e.perception.types import Detection, Segmentation

    truth = masks_at(moved=(0.04, 0.03))
    roles = {"red block": "moved", "white bowl": "target"}
    calls = []

    class FakeDetector(Detector):
        name = "hf.detection"

        def detect(self, image, classes=None):
            view = view_of(image)
            calls.append((view, list(classes), dict(self.params)))
            found = []
            for label in classes:  # a weaker candidate first: the best score has to be picked, not the first hit
                found.append(Detection((5.0, 5.0, 60.0, 40.0), label, 0.2))
                found.append(Detection(box_of(truth[f"{view}/{roles[label]}"]), label, 0.9))
            return found

    class FakeSegmenter(Segmenter):
        name = "sam2"

        def segment(self, video, prompts, frames, cameras=None):
            assert list(frames) == [0, 1, 2] and len(video) == 3
            calls.append(("segment", [prompt.object_id for prompt in prompts], dict(self.params)))
            result = Segmentation(*video.size)
            for prompt in prompts:
                mask = truth[f"{view_of(video.read(0))}/{prompt.object_id}"]
                assert prompt.frame == 0 and prompt.box == box_of(mask)
                result.track(prompt.object_id).set(0, mask)
            return result

    inputs = write_inputs(tmp_path / "input")
    baseline = write_baseline(tmp_path / "baseline", labels=("the red block", target_label))
    for view, grey in (("ext1", 40), ("ext2", 210)):
        writer = cv2.VideoWriter(str(inputs / f"{view}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, SIZE)
        assert writer.isOpened()
        for _ in range(5):
            writer.write(np.full((SIZE[1], SIZE[0], 3), grey, dtype=np.uint8))
        writer.release()
    registry.register(FakeDetector)
    registry.register(FakeSegmenter)
    try:
        evidence = placement.reconstruct(inputs, baseline, tmp_path / "output")
    finally:
        registry.unregister("detection", "hf.detection")
        registry.unregister("segmentation", "sam2")

    roles_found = [roles[label] for label in looked_for]
    assert [call[:2] for call in calls] == [("ext1", looked_for), ("segment", roles_found), ("ext2", looked_for), ("segment", roles_found)]
    assert calls[0][2] == {"model_id": placement.DETECTOR, "min_score": 0.03}
    assert calls[1][2] == {"model_id": placement.SEGMENTER}
    record = evidence["masks"]
    assert record["source"] == "models" and record["labels"] == dict(zip(roles_found, looked_for))
    assert [model["model"] for model in record["models"]] == ["hf.detection", "sam2"]
    for view in placement.VIEWS:
        assert set(record["views"][view]) == set(roles_found)
        assert record["views"][view]["moved"] == {"box": list(box_of(truth[f"{view}/moved"])), "score": 0.9, "candidates": 2}
    supplied = placement.reconstruct(inputs, baseline, tmp_path / "supplied", masks=truth)
    assert evidence["objects"]["moved"] == supplied["objects"]["moved"] and evidence["objects"]["moved"]["move_m"]
    if "target" in roles_found:
        assert evidence["objects"]["target"] == supplied["objects"]["target"]
    else:
        assert evidence["objects"]["target"]["kept"] == "mask missing in a view"
        assert evidence["objects"]["target"]["mask_px"] == {"ext1": None, "ext2": None}
    assert (tmp_path / "output/scene.xml").read_bytes() == (tmp_path / "supplied/scene.xml").read_bytes()


# ---------------------------------------------------------------- recorded prototype decisions

def recorded():
    found = sorted(path for path in Path(FIXTURES).iterdir() if (path / "expected.json").is_file()) if FIXTURES else []
    return found or [None]


def prototype_reason(text):
    """The prototype wrote the measured numbers into two of its reasons and had three names for a missing mask."""
    if text.startswith("views disagree"):
        return "views disagree"
    if text.endswith("mm away"):
        return "too far"
    return "mask missing in a view" if text in ("not detected", "nothing detected", "no mask in both views") else text


@pytest.mark.skipif(not FIXTURES, reason="set V2E_DEMO_PLACEMENT_FIXTURES to the folder of recorded prototype fixtures")
@pytest.mark.parametrize("fixture", recorded(), ids=lambda path: path.name if path else "none")
def test_recorded_prototype_decisions_are_reproduced(tmp_path, mujoco, fixture):
    assert fixture is not None, f"no fixture with an expected.json in {FIXTURES}"
    expected = json.loads((fixture / "expected.json").read_text())
    evidence = placement.reconstruct(fixture / "input", fixture / "baseline", tmp_path / "output",
                                     masks=fixture / "masks.npz", fill_release_surface=True)
    fill = evidence["release_surface_fill"]
    assert [{"placement": "placement", "release_surface_fill": "interior"}[change] for change in evidence["changes"]] == expected["steps"]
    moves = {role: row["move_m"] for role, row in evidence["objects"].items() if row["move_m"]}
    moves.update({name: row["move_m"] for name, row in evidence["companions"].items()})
    assert set(moves) == set(expected["deltas"])
    for name, move in moves.items():
        np.testing.assert_allclose(move, expected["deltas"][name], rtol=0, atol=1e-5)
    kept = {role: row["kept"] for role, row in evidence["objects"].items() if row["kept"]}
    assert kept == {role: prototype_reason(text) for role, text in expected["kept"].items()}

    ours, theirs = (
        {body.get("name"): body for body in ET.parse(folder / "scene.xml").findall("worldbody/body")}
        for folder in (tmp_path / "output", fixture / "expected")
    )
    assert list(ours) == list(theirs)
    for name in ours:
        np.testing.assert_allclose(vector(ours[name], "pos"), vector(theirs[name], "pos"), rtol=0, atol=1e-5)
    geoms = [body.find(f"geom[@name='{placement.FILL_GEOM}']") for body in (ours["target"], theirs["target"])]
    assert (geoms[0] is None) == (geoms[1] is None) == (expected["fill"] is None) == (not fill["applied"])
    if fill["applied"]:
        for key in ("pos", "size", "quat"):
            np.testing.assert_allclose(vector(geoms[0], key), vector(geoms[1], key), rtol=0, atol=1e-4)
        assert expected["fill"]["depth_m"] == placement.FILL_BELOW_TOP_M
        for key in ("min", "max"):
            np.testing.assert_allclose(fill["target_bounds_m"][key], expected["fill"]["box"][key], rtol=0, atol=1e-5)
    mujoco.MjModel.from_xml_path(str(tmp_path / "output/scene.xml"))
