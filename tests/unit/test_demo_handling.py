# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Revising a demo submission from how its moved object is seen to be handled.

The scene is synthetic: two calibrated cameras look at a tabletop with a pen and a narrow cup; the
tracks are a known path projected into both views and the masks are the pen's projected outline.
"""

import json
import runpy
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from openbeam_v2e.reconstruct import demo_handling as handling
from openbeam_v2e.reconstruct import demo_tracks as tracks

SIZE = (640, 480)
FRAMES = 60
PEN_AT, PEN_YAW = np.array([0.40, -0.05]), np.radians(40.0)  # where the videos show the pen
CUP_AT = np.array([0.62, 0.12])  # where the pen is let go
BASELINE_PEN, BASELINE_CUP = np.array([0.46, -0.02]), np.array([0.70, 0.20])  # where the baseline has the two bodies
RADIUS, HALF_LENGTH = 0.008, 0.05
CUP_HALF, CUP_HEIGHT = 0.05, 0.07
RELEASE_RISE = 0.048
IN_THE_CUP = "Put the pen in the cup"


def look_at(position, focus, focal=700.0):
    position = np.asarray(position, dtype=float)
    forward = np.asarray(focus, dtype=float) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
    pose[:3, 3] = position
    return {"fx": focal, "fy": focal, "cx": SIZE[0] / 2 - 0.5, "cy": SIZE[1] / 2 - 0.5, "width": SIZE[0], "height": SIZE[1], "pose_camera_to_base": pose.tolist()}


CALIBRATION = {"ext1": look_at((0.5, -0.9, 0.6), (0.5, 0.0, 0.0)), "ext2": look_at((1.3, 0.3, 0.7), (0.5, 0.0, 0.0))}


def pixel(view, point):
    camera = CALIBRATION[view]
    pose = np.array(camera["pose_camera_to_base"])
    local = (np.asarray(point, dtype=float) - pose[:3, 3]) @ pose[:3, :3]
    return np.array([camera["fx"] * local[0] / local[2] + camera["cx"], camera["fy"] * local[1] / local[2] + camera["cy"]])


def pen_masks(centre=PEN_AT, yaw=PEN_YAW):
    axis, side = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    ring = [RADIUS * (np.cos(a) * side + np.sin(a) * np.array([0, 0, 1.0])) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    points = [np.array([*centre, RADIUS]) + s * HALF_LENGTH * axis + offset for s in (-1, 1) for offset in ring]
    masks = {}
    for view in tracks.VIEWS:
        edges = ConvexHull(np.array([pixel(view, p) for p in points])).equations
        columns, rows = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
        masks[f"{view}/moved"] = (columns[..., None] * edges[:, 0] + rows[..., None] * edges[:, 1] + edges[:, 2] <= 0).all(axis=-1)
    return masks


def carried(start=(*PEN_AT, RADIUS), over=CUP_AT, rise=RELEASE_RISE, fall=True, moves=True):
    """Positions per frame: still, lifted 100 mm, carried over the cup, lowered to `rise` above the start, let go."""
    start = np.asarray(start, dtype=float)
    if not moves:
        return np.array([start] * FRAMES)
    high = start + [0, 0, 0.100]
    above = np.array([*over, high[2]])
    release = np.array([*over, start[2] + rise])
    path = [start.copy() for _ in range(15)]
    path += [start + (high - start) * k / 10 for k in range(1, 11)]
    path += [high + (above - high) * k / 15 for k in range(1, 16)]
    path += [above + (release - above) * k / 5 for k in range(1, 6)]
    rest = np.array([*over, start[2] + 0.008 if fall else release[2]])
    path += [rest.copy() for _ in range(FRAMES - len(path))]
    return np.array(path)


def tracks_of(moved=None, target=None):
    moved = carried() if moved is None else moved
    def series(view, path):
        return [{"area": 400, "centre": pixel(view, point).tolist(), "box": [0, 0, 1, 1]} for point in path]

    views = {}
    for view in tracks.VIEWS:
        views[view] = {"size": list(SIZE), "kept": list(range(FRAMES)), "tracks": {"moved": series(view, moved)}}
        if target is not None:
            views[view]["tracks"]["target"] = series(view, [target] * FRAMES)
    return {"schema": tracks.SCHEMA, "views": views}


def write_inputs(folder, instruction=IN_THE_CUP):
    folder.mkdir()
    (folder / "cameras.json").write_text(json.dumps(CALIBRATION))
    (folder / "instruction.txt").write_text(instruction + "\n")
    return folder


def write_baseline(folder, *, cup_height=CUP_HEIGHT, cup_half=CUP_HALF, pen_height=RADIUS, pen="capsule", cup_free=False, fill_top=None):
    """A table, a pen lying where the videos do not show it, and an open cup of four walls and a floor."""
    folder.mkdir()
    (folder / "README.md").write_text("Synthetic tabletop.\n")
    (folder / "objects.json").write_text(json.dumps({"objects": [{"id": "table", "label": "table"}, {"id": "moved", "label": "the pen"}, {"id": "target", "label": "a cup"}]}))
    z, t = cup_height / 2, 0.003
    walls = "".join(
        f'<geom type="box" size="{sx} {sy} {z}" pos="{px} {py} {z}"/>'
        for sx, sy, px, py in ((t, cup_half, cup_half - t, 0), (t, cup_half, t - cup_half, 0), (cup_half, t, 0, cup_half - t), (cup_half, t, 0, t - cup_half))
    )
    fill = "" if fill_top is None else f'<geom name="{handling.FILL_GEOM}" type="box" size="0.04 0.04 {fill_top / 2}" pos="0 0 {fill_top / 2}" rgba="0 0 0 0" mass="0"/>'
    shape = (
        f'<geom name="pen" type="capsule" size="{RADIUS} {HALF_LENGTH}" euler="0 1.5707963 0" rgba=".1 .3 .8 1" friction=".6 .004 .0002" priority="1"/>'
        if pen == "capsule"
        else f'<geom name="bar" type="box" size="{HALF_LENGTH} {RADIUS} {RADIUS}" rgba=".1 .3 .8 1"/>'
        if pen == "bar"
        else f'<geom name="block" type="box" size="0.02 0.02 {RADIUS}" rgba=".1 .3 .8 1"/>'
    )
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<!-- synthetic tabletop written by the test -->",
        '<mujoco model="synthetic tabletop">',
        '  <compiler angle="radian"/>',
        "  <worldbody>",
        "    <!-- the support keeps its name -->",
        '    <body name="table" pos="0.5 0 -0.02"><geom name="support" type="box" size="0.5 0.5 0.02" rgba=".7 .6 .4 1"/></body>',
        f'    <body name="moved" pos="{BASELINE_PEN[0]} {BASELINE_PEN[1]} {pen_height}"><freejoint/>{shape}</body>',
        (
            f'    <body name="target" pos="{BASELINE_CUP[0]} {BASELINE_CUP[1]} 0">{"<freejoint/>" if cup_free else ""}'
            f'<geom type="box" size="{cup_half} {cup_half} 0.003" pos="0 0 0.003"/>{walls}{fill}</body>'
        ),
        "  </worldbody>",
        "</mujoco>",
        "",
    ]
    (folder / "scene.xml").write_text("\n".join(lines))
    return folder


def run(tmp_path, *, found=None, masks=None, instruction=IN_THE_CUP, margin=0.0, surface=False, **scene):
    inputs = write_inputs(tmp_path / "input", instruction)
    baseline = write_baseline(tmp_path / "baseline", **scene)
    evidence = handling.reconstruct(
        inputs, baseline, tmp_path / "output", tracks=tracks_of() if found is None else found, masks=pen_masks() if masks is None else masks, clearance_margin_m=margin, release_surface=surface
    )
    return evidence, baseline, tmp_path / "output"


def compiled(mujoco, folder):
    model = mujoco.MjModel.from_xml_path(str(folder / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return model, data


def box_bounds(model, data, geom):
    signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    corners = data.geom_xpos[geom] + (signs * model.geom_size[geom]) @ data.geom_xmat[geom].reshape(3, 3).T
    return corners.min(axis=0), corners.max(axis=0)


def files(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


@pytest.fixture
def mujoco():
    pytest.importorskip("cv2")
    return pytest.importorskip("mujoco")


# ---------------------------------------------------------------- decisions, without a scene


def test_a_body_goes_to_its_tracks_start_sideways_beyond_25_mm_and_in_height_between_20_and_120_mm():
    bounds = {"min": [0.0, 0.0, 0.0], "max": [0.1, 0.1, 0.02]}
    def at(*offset):
        return {"start": np.array([0.05, 0.05, 0.01]) + offset}

    assert handling.placement_from_track(None, bounds, sideways=True) == [0.0, 0.0, 0.0]
    assert handling.placement_from_track(at(0.02, 0.0, 0.0), bounds, sideways=True) == [0.0, 0.0, 0.0]
    assert handling.placement_from_track(at(0.4, -0.3, 0.019), bounds, sideways=True) == pytest.approx([0.4, -0.3, 0.0])  # however far
    assert handling.placement_from_track(at(0.0, 0.0, 0.06), bounds, sideways=True) == pytest.approx([0.0, 0.0, 0.06])
    assert handling.placement_from_track(at(0.0, 0.0, -0.13), bounds, sideways=True) == [0.0, 0.0, 0.0]  # a wrong track, not a misplaced body
    assert handling.placement_from_track(at(0.4, 0.0, -0.05), bounds, sideways=False) == pytest.approx([0.0, 0.0, -0.05])


def test_a_resting_place_counts_when_it_is_seen_steadily_at_a_size_like_the_starts():
    steady = {"end": [0, 0, 0], "travel_m": 0.2, "end_frames": 6, "end_spread_m": 0.004, "end_area_ratio": [0.9, 1.1]}
    assert handling.seen_steadily(steady) and not handling.seen_steadily(None) and not handling.seen_steadily({"start": [0, 0, 0]})
    for key, value in (("travel_m", 0.04), ("end_frames", 3), ("end_spread_m", 0.031), ("end_area_ratio", [0.39, 1.0])):
        assert not handling.seen_steadily({**steady, key: value})


def test_the_target_moves_the_least_distance_that_brings_the_release_into_its_middle_half():
    target = {"min": [0.60, 0.10, 0.0], "max": [0.80, 0.30, 0.07]}  # centre (0.70, 0.20), half 0.10
    pen = {"min": [0.35, -0.10, 0.0], "max": [0.45, 0.0, 0.016]}
    start = [0.40, -0.05, 0.008]
    assert handling.target_shift([0.50, 0.20], target, start, pen) == pytest.approx([-0.15, 0.0, 0.0])
    assert handling.target_shift([0.50, 0.08], target, start, pen) == pytest.approx([-0.15, -0.07, 0.0])
    assert handling.target_shift([0.62, 0.28], target, start, pen) is None  # over the outline already
    assert handling.target_shift([0.595, 0.20], target, start, pen) == pytest.approx([-0.055, 0.0, 0.0])
    assert handling.target_shift([0.36, -0.07], target, start, pen) is None  # it would cover the place the pen starts from


def test_a_fitted_rod_is_built_only_when_it_lies_flat_where_the_track_starts():
    rod = {"status": "rod", "tilt_deg": 4.0, "centre_m": [0.40, -0.05, 0.008]}
    rest = {"start": np.array([0.41, -0.04, 0.008])}
    assert handling.rod_applies(rod, rest) is None
    assert handling.rod_applies({"status": "not long enough in either view"}, rest) == "not long enough in either view"
    assert handling.rod_applies({**rod, "tilt_deg": 31.0}, rest) == "the rod does not lie flat"
    assert handling.rod_applies(rod, None) == "no two-view start to check the rod against"
    assert handling.rod_applies(rod, {"start": np.array([0.46, -0.05, 0.008])}) == "the fitted rod is not where the tracked object starts"


# ---------------------------------------------------------------- the revised scene


def test_the_pen_becomes_a_square_rod_where_the_videos_show_it_and_the_cup_goes_under_the_release(tmp_path, mujoco):
    evidence, baseline, output = run(tmp_path)
    assert evidence["schema"] == handling.SCHEMA == "v2e.demo-handling/1" and evidence["state"] == "revised"
    assert evidence["work_surface"] == "table" and evidence["standing_on_it"] == ["moved", "target"]
    assert evidence["moved_track"]["carried_path"]["status"] == "carried" and evidence["release_from"] == "carried path"
    model, data = compiled(mujoco, output)
    rod = model.geom("moved_rod").id
    assert model.geom_type[rod] == mujoco.mjtGeom.mjGEOM_BOX and model.geom_bodyid[rod] == model.body("moved").id
    # the pen was one round geom: the box collides unseen, and a capsule of the masks' length is what is drawn
    look = model.geom("moved_rod_look").id
    assert (model.geom_bodyid == model.body("moved").id).sum() == 2 and model.geom_rgba[rod][3] == 0 and model.geom_contype[rod] == 1
    assert model.geom_type[look] == mujoco.mjtGeom.mjGEOM_CAPSULE and model.geom_contype[look] == 0 and model.geom_conaffinity[look] == 0
    assert model.geom_rgba[look] == pytest.approx([0.1, 0.3, 0.8, 1.0]) and data.geom_xpos[look] == pytest.approx(data.geom_xpos[rod], abs=1e-9)
    assert abs(data.geom_xmat[look].reshape(3, 3)[:, 2] @ data.geom_xmat[rod].reshape(3, 3)[:, 0]) == pytest.approx(1.0)  # along the rod
    low, _ = box_bounds(model, data, rod)
    assert data.geom_xpos[rod][:2] == pytest.approx(PEN_AT, abs=0.005) and low[2] == pytest.approx(0.0, abs=1e-4)
    axis = data.geom_xmat[rod].reshape(3, 3)[:, 0]
    assert np.degrees(np.arccos(abs(axis @ [np.cos(PEN_YAW), np.sin(PEN_YAW), 0.0]))) < 3
    built = evidence["rod"]["built"]
    assert built["baseline_rod_agreed"] is False and built["round_look"] is True and built["width_m"] == pytest.approx(2 * RADIUS - handling.ROD_SPILL_M, abs=0.004)
    assert model.geom_size[look][:2] == pytest.approx([built["width_m"] / 2, (built["length_m"] - 2 * handling.ROD_END_M) / 2 - built["width_m"] / 2], abs=1e-6)
    assert model.geom_size[rod] == pytest.approx([built["length_m"] / 2, built["width_m"] / 2, built["width_m"] / 2], abs=1e-6)
    assert built["length_m"] == pytest.approx(2 * HALF_LENGTH + 2 * handling.ROD_END_M, abs=0.012)
    assert model.body_mass[model.body("moved").id] == pytest.approx(mujoco.MjModel.from_xml_path(str(baseline / "scene.xml")).body_mass[2], rel=1e-3)
    element = next(body for body in ET.parse(output / "scene.xml").iter("body") if body.get("name") == "moved")
    assert element.find("freejoint") is not None and element.find("geom").get("friction") == ".6 .004 .0002" and element.find("geom").get("rgba") == "0 0 0 0"

    # the release is 220 mm and 170 mm from the start; the cup comes just far enough to have it in its middle half
    cup = data.xpos[model.body("target").id]
    assert cup[:2] == pytest.approx(CUP_AT + handling.TARGET_INNER_SHARE * CUP_HALF, abs=0.006)
    assert evidence["placed"]["target"][:2] == pytest.approx(cup[:2] - BASELINE_CUP, abs=1e-6)
    # a cup narrower than the gripper: its rim goes 5 mm under the pen's bottom at the release
    assert evidence["release"]["predicted_bottom_m"] == pytest.approx(RELEASE_RISE, abs=0.003)
    assert evidence["release"]["rim_lowered_m"] == pytest.approx(CUP_HEIGHT - (RELEASE_RISE - handling.PASS_OVER_M), abs=0.003)
    assert cup[2] == pytest.approx(-evidence["release"]["rim_lowered_m"], abs=1e-6)
    # neither margin nor fill without their flags
    assert evidence["clearance"] == {"requested_m": 0.0, "applied": False, "reason": "not requested"}
    assert evidence["skirts"] == {} and evidence["rests_m"] == {} and evidence["release"]["surface_requested"] is False
    assert data.xpos[model.body("table").id][2] == pytest.approx(-0.02) and handling.FILL_GEOM not in [model.geom(g).name for g in range(model.ngeom)]

    before, after = files(baseline), files(output)
    assert json.loads(after.pop(handling.EVIDENCE_FILE)) == json.loads(json.dumps(evidence, default=handling._plain))
    assert [name for name in before if before[name] != after[name]] == ["scene.xml"] and set(before) == set(after)
    assert b"<!-- synthetic tabletop written by the test -->" in after["scene.xml"] and b"<!-- the support keeps its name -->" in after["scene.xml"]


def test_a_rod_that_was_a_box_stays_one_visible_box(tmp_path, mujoco):
    evidence, _, output = run(tmp_path, pen="bar")
    assert evidence["rod"]["built"]["round_look"] is False
    model, _ = compiled(mujoco, output)
    rod = model.geom("moved_rod").id
    assert (model.geom_bodyid == model.body("moved").id).sum() == 1 and model.geom_rgba[rod] == pytest.approx([0.1, 0.3, 0.8, 1.0])


def test_a_baseline_rod_that_agrees_with_the_fit_keeps_its_place_and_only_turns_square(tmp_path, mujoco):
    masks = pen_masks(BASELINE_PEN + [0.008, 0.004], yaw=np.radians(8.0))
    found = tracks_of(carried(start=(*(BASELINE_PEN + [0.008, 0.004]), RADIUS)))
    evidence, _, output = run(tmp_path, found=found, masks=masks)
    built = evidence["rod"]["built"]
    assert built["baseline_rod_agreed"] is True and built["yaw_deg"] == pytest.approx(0.0, abs=1e-6)
    assert built["width_m"] == pytest.approx(2 * RADIUS) and built["length_m"] == pytest.approx(2 * HALF_LENGTH + 2 * RADIUS)
    model, data = compiled(mujoco, output)
    assert data.geom_xpos[model.geom("moved_rod").id] == pytest.approx([*BASELINE_PEN, RADIUS], abs=1e-4)
    assert "moved" not in evidence["placed"] or not any(evidence["placed"]["moved"])


def test_the_clearance_margin_lowers_the_tables_collider_and_extends_the_pen_down_to_it(tmp_path, mujoco):
    evidence, baseline, output = run(tmp_path, margin=0.015)
    assert evidence["clearance"] == {"requested_m": 0.015, "applied": True, "reason": None} and evidence["skirts"] == {"moved": 1}
    model, data = compiled(mujoco, output)
    # the table keeps its look where it is and stops colliding; an invisible copy collides 15 mm lower
    seen, collider = model.geom("support").id, model.geom("support_collider").id
    assert data.xpos[model.body("table").id][2] == pytest.approx(-0.02) and model.geom_bodyid[collider] == model.body("table").id
    assert model.geom_contype[seen] == 0 and model.geom_conaffinity[seen] == 0 and model.geom_rgba[seen][3] == 1
    assert box_bounds(model, data, seen)[1][2] == pytest.approx(0.0) and box_bounds(model, data, collider)[1][2] == pytest.approx(-0.015)
    assert model.geom_contype[collider] == 1 and model.geom_rgba[collider][3] == 0 and model.geom_size[collider] == pytest.approx(model.geom_size[seen])
    rod, skirt = model.geom("moved_rod").id, model.geom("moved_skirt_0").id
    rod_low, rod_high = box_bounds(model, data, rod)
    skirt_low, skirt_high = box_bounds(model, data, skirt)
    assert rod_low[2] == pytest.approx(0.0, abs=1e-4)  # the pen keeps its height
    assert skirt_low[2] == pytest.approx(-0.015 + handling.GAP_M, abs=2e-4) and skirt_high[2] > rod_low[2]
    assert skirt_low[:2] == pytest.approx(rod_low[:2], abs=1e-3) and skirt_high[:2] == pytest.approx(rod_high[:2], abs=1e-3)  # its own outline
    assert model.geom_bodyid[skirt] == model.body("moved").id and model.geom_friction[skirt][0] == pytest.approx(0.15) and model.geom_rgba[skirt][3] == 0
    pen_mass = mujoco.MjModel.from_xml_path(str(baseline / "scene.xml")).body_mass[2]
    assert model.geom_priority[skirt] == model.geom_priority[rod] + 1 and model.body_mass[model.body("moved").id] == pytest.approx(pen_mass + 0.0005, rel=1e-3)
    # the cup is fixed: it keeps its height by itself, apart from its rim; the predicted bottom now starts 15 mm lower
    assert evidence["release"]["predicted_bottom_m"] == pytest.approx(RELEASE_RISE - 0.015, abs=0.003)


def test_the_margin_is_left_out_when_the_moved_object_does_not_stand_on_the_work_surface(tmp_path, mujoco):
    evidence, _, output = run(tmp_path, margin=0.015, pen_height=0.05, found=tracks_of(carried(moves=False)))
    assert evidence["clearance"] == {"requested_m": 0.015, "applied": False, "reason": "the moved object does not stand on the work surface"}
    model, data = compiled(mujoco, output)
    assert data.xpos[model.body("table").id][2] == pytest.approx(-0.02) and evidence["state"] == "original"


def test_the_release_surface_is_raised_to_the_release_under_the_rim(tmp_path, mujoco):
    evidence, _, output = run(tmp_path, surface=True, fill_top=0.01)
    release = evidence["release"]
    model, data = compiled(mujoco, output)
    fill = model.geom(handling.FILL_GEOM).id
    low, high = box_bounds(model, data, fill)
    rim = data.xpos[model.body("target").id][2] + CUP_HEIGHT
    assert release["surface_top_m"] == pytest.approx(high[2]) == pytest.approx(min(release["predicted_bottom_m"] - handling.SURFACE_BELOW_M, rim - handling.RIM_ABOVE_M))
    assert high[2] == pytest.approx(rim - handling.RIM_ABOVE_M, abs=1e-6)  # here the rim, lowered to 5 mm under the pen, is what limits it
    assert high[:2] - low[:2] == pytest.approx([2 * handling.FILL_SHARE * CUP_HALF] * 2, abs=1e-6)
    assert model.geom_rgba[fill][3] == 0 and model.geom_contype[fill] == 1 and [model.geom(g).name for g in range(model.ngeom)].count(handling.FILL_GEOM) == 1


@pytest.mark.parametrize(
    "instruction, scene, found, kept",
    [
        ("Put the pen on the cup", {}, None, "instruction has no in, into or inside"),
        (IN_THE_CUP, {"cup_half": 0.3}, None, "target is a work surface"),
        (IN_THE_CUP, {"cup_half": 0.10}, "still", "no carried path"),
    ],
)
def test_the_release_surface_is_left_out_and_the_reason_recorded(tmp_path, mujoco, instruction, scene, found, kept):
    evidence, _, output = run(tmp_path, surface=True, instruction=instruction, found=tracks_of(carried(moves=False)) if found else None, **scene)
    assert evidence["release"]["surface_kept"] == kept and "surface_top_m" not in evidence["release"]
    model, _ = compiled(mujoco, output)
    assert handling.FILL_GEOM not in [model.geom(g).name for g in range(model.ngeom)]


def test_without_a_carried_path_a_narrow_container_gets_the_surface_20_mm_under_its_rim(tmp_path, mujoco):
    evidence, _, output = run(tmp_path, surface=True, found=tracks_of(carried(moves=False)), masks={})
    assert evidence["release"]["surface_from"] == "no carried path: 20 mm under the rim of a narrow container"
    model, data = compiled(mujoco, output)
    _, high = box_bounds(model, data, model.geom(handling.FILL_GEOM).id)
    assert high[2] == pytest.approx(CUP_HEIGHT - handling.NO_PATH_BELOW_RIM_M, abs=1e-6) and evidence["state"] == "revised"
    assert data.xpos[model.body("target").id][:2] == pytest.approx(BASELINE_CUP)  # nothing says where the pen went
    (tmp_path / "again").mkdir()
    again, _, _ = run(tmp_path / "again", surface=True, found=tracks_of(carried(moves=False)), masks={}, fill_top=0.03)
    assert again["release"]["surface_kept"] == "no carried path (the earlier fill stays)" and again["state"] == "original"


def test_a_block_seen_higher_than_the_baseline_has_it_is_raised_onto_a_rest_that_the_manifest_lists(tmp_path, mujoco):
    found = tracks_of(carried(start=(*(BASELINE_PEN + [0.004, 0.0]), RADIUS + 0.05)))
    evidence, baseline, output = run(tmp_path, found=found, masks={}, pen="block")
    assert evidence["placed"]["moved"] == pytest.approx([0.0, 0.0, 0.05], abs=1e-6) and evidence["rod"]["kept"] == "mask missing in a view"
    assert evidence["rests_m"]["moved"] == pytest.approx([0.04 * 0.85, 0.04 * 0.85, 0.05 - handling.GAP_M], abs=1e-6)
    model, data = compiled(mujoco, output)
    low, high = box_bounds(model, data, model.geom("rest_moved").id)
    assert model.body(model.geom_bodyid[model.geom("rest_moved").id]).name == handling.REST_BODY and low[2] == pytest.approx(0.0) and high[2] == pytest.approx(0.05 - handling.GAP_M)
    manifest = json.loads((output / "objects.json").read_text())
    assert manifest["objects"][-1] == {"id": "rest", "label": "support surface"} and len(manifest["objects"]) == 4
    before, after = files(baseline), files(output)
    assert sorted(name for name in before if before[name] != after[name]) == ["objects.json", "scene.xml"]


def test_a_track_that_never_moves_changes_nothing(tmp_path, mujoco):
    evidence, baseline, output = run(tmp_path, found=tracks_of(carried(moves=False)))
    assert evidence["state"] == "original" and evidence["placed"] == {} and evidence["rod"]["kept"] == "the tracked object is not seen to move"
    assert evidence["moved_track"]["carried_path"]["status"] == "the tracked object is not seen to move"
    before, after = files(baseline), files(output)
    after.pop(handling.EVIDENCE_FILE)
    assert before == after


def test_a_free_target_is_not_lowered_at_its_rim(tmp_path, mujoco):
    evidence, _, _ = run(tmp_path, cup_free=True)
    assert "rim_lowered_m" not in evidence["release"]


@pytest.mark.parametrize("problem", ["no target", "negative margin", "output inside the baseline", "output exists"])
def test_failure_leaves_no_output_and_no_scratch(tmp_path, mujoco, problem):
    inputs, baseline = write_inputs(tmp_path / "input"), write_baseline(tmp_path / "baseline")
    output, options, error = tmp_path / "output", {}, ValueError
    if problem == "no target":
        scene = baseline / "scene.xml"
        scene.write_text(scene.read_text().replace('name="target"', 'name="cup"'))
    elif problem == "negative margin":
        options["clearance_margin_m"] = -0.001
    elif problem == "output inside the baseline":
        output = baseline / "output"
    else:
        output.mkdir()
        error = FileExistsError
    with pytest.raises(error):
        handling.reconstruct(inputs, baseline, output, tracks=tracks_of(), masks=pen_masks(), **options)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(["baseline", "input"] + (["output"] if problem == "output exists" else []))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # runpy runs a module that is already imported
def test_command_reads_the_tracks_folder_and_prints_the_evidence(tmp_path, mujoco, monkeypatch, capsys):
    inputs, baseline = write_inputs(tmp_path / "input"), write_baseline(tmp_path / "baseline")
    tracks.save(tmp_path / "tracks", tracks_of(), pen_masks())
    monkeypatch.setattr(
        sys, "argv", ["demo_handling", str(inputs), str(baseline), str(tmp_path / "output"), "--tracks", str(tmp_path / "tracks"), "--clearance-margin", "15", "--release-surface"]
    )
    runpy.run_module("openbeam_v2e.reconstruct.demo_handling", run_name="__main__")
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads((tmp_path / "output" / handling.EVIDENCE_FILE).read_text())
    assert printed["clearance"]["applied"] is True and printed["rod"]["built"]["length_m"] > 0.1 and "surface_top_m" in printed["release"]
