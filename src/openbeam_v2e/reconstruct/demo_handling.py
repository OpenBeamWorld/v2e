# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Revise a demo submission from how its moved object is seen to be handled.

A RoboSimReady demo submission is a MuJoCo scene (`scene.xml` with `objects.json`) in which the
recorded robot motion is replayed. The replay closes the fingers where the real gripper closed and
opens them where it opened, so the scene has to agree with the gripper's path to about a
centimetre. This step reads an existing submission and the tracks of `demo_tracks`, and writes a
corrected copy. Install the `demo-workspace` extra and run:

    python -m openbeam_v2e.reconstruct.demo_handling INPUT BASELINE OUTPUT --tracks TRACKS [--masks MASKS.npz]

INPUT is a RoboSimReady demo input directory. BASELINE is a self-contained MuJoCo submission whose
top-level bodies include `moved` and `target`. TRACKS is a `demo-tracks.json` or the folder that
holds it; `--masks` defaults to the `demo-masks.npz` beside it. OUTPUT must be a new folder outside
INPUT and BASELINE. It receives a complete copy of BASELINE in which `scene.xml` can differ, and
`objects.json` when a rest is added, plus the evidence file `demo-handling.json`
(`v2e.demo-handling/1`). Nothing but the calibration, the tracks, the masks, the instruction and
the baseline is read: no robot log.

What is measured and applied, in this order:

1. Place. A track that is seen to move is the carried object. The `moved` body goes to the
   track's two-view start: sideways when the centre of its bounds is more than 25 mm off, however
   far, and in height when it is 20 to 120 mm off. The `target` goes to its own track's height
   under the same limits.
2. Rod. A moved object whose two masks give a lying rod (`demo_tracks.rod_axis`) is rebuilt along
   that axis as one box of square section, as wide as the masks less 2 mm and 8 mm longer at each
   end than they show. Flat sides hold between the pads at any height; a round section only at
   its middle. Where the baseline's own rod already agrees with the fit it keeps its place, length
   and thickness, and only its section changes. A body that was one round geom keeps a round
   look: the box is not drawn, and a capsule of the masks' length that does not collide is.
3. Release. The carried path gives where the object is let go relative to where it is picked up.
   A target that is not under that point is shifted sideways by the least distance that brings
   the point into the middle half of its outline. A target narrower than the open gripper
   (0.14 m) cannot have had the gripper inside it, so its rim is lowered to 5 mm under the
   object's bottom at the release, by at most 40 mm.

Two further changes are off by default because they are margins and accommodations, not
measurements. Say so when reporting a result that uses them.

`--clearance-margin MM` lowers what the work surface collides with by that much where the moved
object stands on it. The replayed arm is stiff: fingertips that come down to a table 2 mm too high
press on it with tens of newtons, and two calibrated cameras do not place a table that well
against the robot. The surface keeps its look at the measured height: its colliding geoms stop
colliding, and invisible copies collide the margin lower. Every free body that stood on the
surface has its solid extended down to them by an invisible box under each collider that reaches
its lowest level (a skirt, with low friction so that the body slides rather than tips), so
objects keep their height. Between the two, the scene shows a table that nothing touches.

`--release-surface` raises the target's interior to the height of the release with one invisible,
massless, colliding box named `release_surface_fill`, kept 4 mm under the rim, when the
instruction contains in, into or inside. Without a carried path a container narrower than the
open gripper gets the box 20 mm under its rim where it has none. The RoboSimReady contact test
accepts a release only onto a surface within 30 mm of the object's predicted bottom
(https://github.com/RoboSimReady/code/issues/2), which a deep container does not offer to an
object that is let fall. The box accommodates that rule. It is not what the container holds, and
an object released into the target rests on it.

A body raised by step 1 above what is under it is put on a rest: a static box in a body named
`rest`, listed in `objects.json` so that the evaluator counts contact with it.

Every threshold below is a module constant. They were chosen on the public RoboSimReady demos, so
results on those demos do not validate them independently.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from openbeam_v2e.reconstruct import demo_tracks
from openbeam_v2e.reconstruct.demo_placement import (
    FILL_GEOM,
    VIEWS,
    _numbers,
    _write_scene,
    body_bounds,
    load_masks,
    load_scene,
    read_cameras,
)

SCHEMA = "v2e.demo-handling/1"
EVIDENCE_FILE = "demo-handling.json"
REST_BODY = "rest"

MOVE_MIN_M = 0.025  # below this sideways offset the baseline's own placement is as good as a mask centre
HEIGHT_MIN_M, HEIGHT_MAX_M = 0.020, 0.120  # a height further off than the upper limit is a wrong track, not a misplaced body
SURFACE_SIDE_M = 0.45  # a body wider than this is a work surface
ON_SURFACE_M = 0.012  # a body whose lowest point is within this of the surface's top stands on it
GAP_M = 0.0005  # left between a body and what it is set on
END_FRAMES_MIN, END_SPREAD_MAX_M, END_AREA_MIN = 4, 0.030, 0.4  # a resting place counts when it is seen steadily, at a size like the start's
TARGET_INNER_SHARE = 0.5  # the release must lie within this share of the target's half size from its centre
TARGET_SHIFT_MIN_M = 0.010
ROD_TILT_MAX_DEG, ROD_TRACK_M, ROD_SPILL_M, ROD_END_M = 30.0, 0.05, 0.002, 0.008
ROD_WIDTH_M, ROD_LENGTH_M = (0.006, 0.045), (0.04, 0.22)
ROD_AGREE_DEG, ROD_AGREE_M, ROD_AGREE_WIDTH_M = 20.0, 0.015, 0.005  # the baseline's own rod agrees with the fit within these
NARROW_M, PASS_OVER_M = 0.14, 0.005  # an opening narrower than the open gripper; the rim lies this far under the passing object
RIM_MIN_M, RIM_MAX_M, RIM_MAX_SHARE = 0.003, 0.040, 0.8
FILL_SHARE, FILL_MIN_M = 0.85, 0.004
SURFACE_BELOW_M, RIM_ABOVE_M, NO_PATH_BELOW_RIM_M = 0.003, 0.004, 0.020
SKIRT_REACH_M = 0.003  # colliders whose lowest point is within this of the body's lowest get a skirt
SKIRT_FRICTION = ".15 .004 .0002"  # sliding, torsional and rolling friction of a skirt, with one more priority than its body
REST_INSET_M, REST_INSET_SHARE = 0.003, 0.15  # a rest is this much smaller than the outline it carries, on every side

_INSIDE = re.compile(r"\b(in|into|inside)\b")
_RING = np.column_stack([np.cos(np.linspace(0, 2 * np.pi, 24, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 24, endpoint=False))])


# ---------------------------------------------------------------- geometry of the compiled scene


def _low_high(bounds: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(bounds["min"], dtype=float), np.asarray(bounds["max"], dtype=float)


def surface_under(model, data, point, exclude: int) -> tuple[float | None, str | None]:
    """Height and top-level body of the first collider under a point, not counting one body.

    Each collider is cast on alone, as the released evaluator does: a scene ray would skip a
    transparent collider and stop at a geom that does not collide.
    """
    import mujoco

    start = np.array([point[0], point[1], point[2] + 0.5])
    down = np.array([0.0, 0.0, -1.0])
    best, owner = None, None
    for geom in np.flatnonzero((model.geom_contype != 0) | (model.geom_conaffinity != 0)):
        root = int(model.body_rootid[model.geom_bodyid[geom]])
        if root == exclude or model.geom_bodyid[geom] == exclude:
            continue
        kind = int(model.geom_type[geom])
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            distance = mujoco.mj_rayMesh(model, data, int(geom), start, down)
        elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
            distance = mujoco.mj_rayHfield(model, data, int(geom), start, down)
        else:
            distance = mujoco.mju_rayGeom(data.geom_xpos[geom], data.geom_xmat[geom], model.geom_size[geom], start, down, kind)
        if distance >= 0 and (best is None or distance < best):
            best, owner = float(distance), model.body(root).name
    return (None, None) if best is None else (float(start[2] - best), owner)


def geom_points(model, data, geom: int) -> np.ndarray:
    """Outline points of one collider in the world frame: corners, rings or mesh vertices."""
    import mujoco

    kind, size = int(model.geom_type[geom]), model.geom_size[geom]  # an int: a NumPy scalar does not compare with the enum everywhere
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        local = size * np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        local = np.concatenate([np.column_stack([size[0] * _RING, np.full(len(_RING), z)]) for z in (-size[1], size[1])])
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        local = np.concatenate(
            [
                np.column_stack([size[0] * np.sqrt(1 - lift * lift) * _RING, np.full(len(_RING), z + sign * size[0] * lift)])
                for z, sign in ((-size[1], -1), (size[1], 1))
                for lift in (0, 0.5, 0.87, 1)
            ]
        )
    elif kind in (mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_SPHERE):
        radii = size if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID else np.full(3, size[0])
        local = radii * np.concatenate([np.column_stack([np.sqrt(1 - z * z) * _RING, np.full(len(_RING), z)]) for z in (-1, -0.87, -0.5, 0, 0.5, 0.87, 1)])
    elif kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        local = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    else:
        local = model.geom_aabb[geom][:3] + model.geom_aabb[geom][3:] * np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    return data.geom_xpos[geom] + local @ data.geom_xmat[geom].reshape(3, 3).T


def _bodies(root: ET.Element) -> dict[str, ET.Element]:
    return {body.get("name"): body for world in root.findall("worldbody") for body in world.findall("body") if body.get("name")}


def _is_free(element: ET.Element) -> bool:
    return element.find("freejoint") is not None or element.find("joint") is not None


def _shift(element: ET.Element, move) -> None:
    tokens = element.get("pos", "0 0 0").split()
    if len(tokens) != 3:
        raise ValueError(f"body {element.get('name')} needs a three-value pos")
    element.set("pos", _numbers([float(token) + delta for token, delta in zip(tokens, move)]))


def _quaternion(matrix: np.ndarray) -> np.ndarray:
    import mujoco

    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, np.ascontiguousarray(matrix).reshape(9))
    return out


def _yaw(angle: float) -> np.ndarray:
    return np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------- decisions (no scene needed)


def placement_from_track(rest: Mapping[str, Any] | None, bounds: Mapping[str, Any], *, sideways: bool) -> list[float]:
    """The move taking a body's bounds centre to its track's start: sideways beyond 25 mm, in height between 20 and 120 mm."""
    if rest is None:
        return [0.0, 0.0, 0.0]
    low, high = _low_high(bounds)
    delta = np.asarray(rest["start"], dtype=float) - (low + high) / 2
    move = [float(delta[0]), float(delta[1]), 0.0] if sideways and np.linalg.norm(delta[:2]) > MOVE_MIN_M else [0.0, 0.0, 0.0]
    if HEIGHT_MIN_M < abs(delta[2]) <= HEIGHT_MAX_M:
        move[2] = float(delta[2])
    return move


def seen_steadily(rest: Mapping[str, Any] | None) -> bool:
    """Whether a track's resting place is seen in enough frames, close together and at a size like the start's."""
    return bool(
        rest is not None
        and "end" in rest
        and rest.get("travel_m", 0.0) > 0.05
        and rest["end_frames"] >= END_FRAMES_MIN
        and rest["end_spread_m"] <= END_SPREAD_MAX_M
        and min(rest["end_area_ratio"]) >= END_AREA_MIN
    )


def target_shift(over, target: Mapping[str, Any], start, moved: Mapping[str, Any]) -> list[float] | None:
    """The least sideways move bringing a point into the middle half of the target's outline, or None to keep it.

    The target stays when the point is already over its outline, when the move is under 10 mm, and
    when the shifted target would cover the place the moved object starts from.
    """
    low, high = _low_high(target)
    half, centre = (high[:2] - low[:2]) / 2, (low[:2] + high[:2]) / 2
    away = np.asarray(over, dtype=float)[:2] - centre
    excess = np.sign(away) * np.maximum(0.0, np.abs(away) - TARGET_INNER_SHARE * half)
    if np.linalg.norm(excess) <= TARGET_SHIFT_MIN_M or not np.any(np.abs(away) > half):
        return None
    moved_low, moved_high = _low_high(moved)
    reach = half + (moved_high[:2] - moved_low[:2]) / 2
    if np.all(np.abs(centre + excess - np.asarray(start, dtype=float)[:2]) - reach < 0):
        return None
    return [float(excess[0]), float(excess[1]), 0.0]


def rod_applies(rod: Mapping[str, Any], rest: Mapping[str, Any] | None) -> str | None:
    """None when a fitted rod can be built, else the reason it is not."""
    if rod.get("status") != "rod":
        return rod.get("status", "no rod")
    if rod["tilt_deg"] > ROD_TILT_MAX_DEG:
        return "the rod does not lie flat"
    if rest is None:
        return "no two-view start to check the rod against"
    if np.linalg.norm(np.asarray(rod["centre_m"])[:2] - np.asarray(rest["start"])[:2]) > ROD_TRACK_M:
        return "the fitted rod is not where the tracked object starts"
    return None


# ---------------------------------------------------------------- edits


def _rebuild_rod(model, data, moved: ET.Element, rod: Mapping[str, Any]) -> dict[str, Any]:
    import mujoco

    body = model.body("moved").id
    centre, direction = np.asarray(rod["centre_m"], dtype=float), np.asarray(rod["direction"], dtype=float)
    width = float(np.clip(2 * rod["radius_m"] - ROD_SPILL_M, *ROD_WIDTH_M))
    length = float(np.clip(rod["length_m"] + 2 * ROD_END_M, *ROD_LENGTH_M))
    own = np.flatnonzero(model.geom_bodyid == body)
    agreed = False
    kind = int(model.geom_type[own[0]]) if len(own) == 1 else -1
    if kind in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)) and model.geom_size[own[0]][1] > 1.5 * model.geom_size[own[0]][0]:
        axis, place = data.geom_xmat[own[0]].reshape(3, 3)[:, 2], data.geom_xpos[own[0]]
        radius, half = float(model.geom_size[own[0]][0]), float(model.geom_size[own[0]][1])
        level = max(np.linalg.norm(axis[:2]) * np.linalg.norm(direction[:2]), 1e-9)
        turn = float(np.degrees(np.arccos(min(1.0, abs(float(axis[:2] @ direction[:2])) / level))))
        if abs(axis[2]) < 0.3 and turn < ROD_AGREE_DEG and np.linalg.norm(place[:2] - centre[:2]) < ROD_AGREE_M and abs(2 * radius - width) < ROD_AGREE_WIDTH_M:
            agreed = True
            centre, direction, width = np.array([place[0], place[1], centre[2]]), (axis if axis @ direction > 0 else -axis), 2 * radius
            length = 2 * half + (2 * radius if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)
    lowest = min(float(geom_points(model, data, g)[:, 2].min()) for g in own)
    mass = max(float(model.body_subtreemass[body]), 0.005)
    source = moved.find("geom")
    contact = {key: source.get(key) for key in ("friction", "solref", "solimp", "priority", "condim") if source is not None and source.get(key)}
    look = {key: source.get(key) for key in ("rgba", "material") if source is not None and source.get(key)}
    round_kinds = [int(k) for k in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID)]
    round_look = len(own) == 1 and int(model.geom_type[own[0]]) in round_kinds
    for child in list(moved):
        if child.tag in ("geom", "inertial", "site"):
            moved.remove(child)
    for key in ("euler", "axisangle", "xyaxes", "zaxis"):
        moved.attrib.pop(key, None)
    yaw = float(np.arctan2(direction[1], direction[0]))
    moved.set("pos", _numbers([centre[0], centre[1], lowest + width / 2]))
    moved.set("quat", _numbers([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], 9))
    box = {"name": "moved_rod", "type": "box", "size": _numbers([length / 2, width / 2, width / 2]), "mass": f"{mass:.5f}", **contact}
    if round_look:
        # A round object keeps a round look: a capsule as long as the masks show it, which does not collide; the box is not drawn.
        seen = length if agreed else max(length - 2 * ROD_END_M, width)
        ET.SubElement(moved, "geom", {**box, "rgba": "0 0 0 0"})
        ET.SubElement(
            moved,
            "geom",
            {"name": "moved_rod_look", "type": "capsule", "size": _numbers([width / 2, max(seen / 2 - width / 2, 0.001)]), "quat": "0.707106781 0 0.707106781 0", "contype": "0", "conaffinity": "0", "mass": "0", **look},
        )
    else:
        ET.SubElement(moved, "geom", {**box, **look})
    return {"length_m": length, "width_m": width, "yaw_deg": float(np.degrees(yaw)), "baseline_rod_agreed": agreed, "round_look": bool(round_look)}


def _lower_colliders(model, data, element: ET.Element, body: int, margin: float) -> int:
    """Lower what a body collides with and keep what it looks like.

    Each colliding geom written directly in the body stops colliding and stays where it is; an
    invisible copy of it, `margin` lower in the world, collides in its place.
    """
    down = data.xmat[body].reshape(3, 3).T @ np.array([0.0, 0.0, -margin])
    declared = element.findall("geom")
    own = np.flatnonzero(model.geom_bodyid == body)
    if len(declared) != len(own):
        raise ValueError(f"the geoms of {element.get('name')} must be written directly in the body")
    made = 0
    for geom, index in zip(declared, own):
        if not (model.geom_contype[index] or model.geom_conaffinity[index]):
            continue
        copy = ET.fromstring(ET.tostring(geom))
        copy.tail = geom.tail
        if copy.get("fromto"):
            ends = np.array(copy.get("fromto").split(), dtype=float).reshape(2, 3) + down
            copy.set("fromto", _numbers(ends.ravel()))
        else:
            copy.set("pos", _numbers(np.array(copy.get("pos", "0 0 0").split(), dtype=float) + down))
        if copy.get("name"):
            copy.set("name", f"{copy.get('name')}_collider")
        copy.attrib.pop("material", None)
        copy.set("rgba", "0 0 0 0")
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
        element.append(copy)
        made += 1
    return made


def _add_skirts(model, data, element: ET.Element, body: int, depth: float) -> int:
    """Extend a free body's solid straight down by `depth`: a box under each collider that reaches its lowest level."""
    import cv2
    import mujoco

    rotation, origin = data.xmat[body].reshape(3, 3), data.xpos[body]
    own = [g for g in np.flatnonzero(model.geom_bodyid == body) if model.geom_contype[g] or model.geom_conaffinity[g]]
    outlines = {g: geom_points(model, data, int(g)) for g in own}
    if not outlines:
        return 0
    lowest = min(points[:, 2].min() for points in outlines.values())
    declared = element.findall("geom")
    made = 0
    for g, points in outlines.items():
        if points[:, 2].min() - lowest > SKIRT_REACH_M:
            continue
        (cx, cy), (w, h), angle = cv2.minAreaRect(points[:, :2].astype(np.float32))
        kind = int(model.geom_type[g])
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:  # under the straight part, not the round ends
            radius = float(model.geom_size[g][0])
            w, h = (max(w - 2 * radius, 2 * radius), h) if w >= h else (w, max(h - 2 * radius, 2 * radius))
        bottom, middle = float(points[:, 2].min()), float((points[:, 2].min() + points[:, 2].max()) / 2)
        round_kinds = (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID)
        top = middle if kind in [int(k) for k in round_kinds] else bottom + min(0.004, middle - bottom)
        centre = np.array([cx, cy, (top + bottom - depth) / 2])
        source = next((geom for geom in declared if geom.get("name") == model.geom(int(g)).name), declared[0] if declared else None)
        attributes = {
            "name": f"{model.body(body).name}_skirt_{made}",
            "type": "box",
            "pos": _numbers(rotation.T @ (centre - origin)),
            "quat": _numbers(_quaternion(rotation.T @ _yaw(np.radians(angle))), 9),
            "size": _numbers([max(w / 2, 0.001), max(h / 2, 0.001), (top - bottom + depth) / 2]),
            "mass": "0.0005",
        }
        for key in ("solref", "solimp", "condim"):
            if source is not None and source.get(key):
                attributes[key] = source.get(key)
        attributes["rgba"] = "0 0 0 0"
        attributes["friction"] = SKIRT_FRICTION
        attributes["priority"] = str(int(source.get("priority", "0")) + 1 if source is not None else 1)
        ET.SubElement(element, "geom", attributes)
        made += 1
    return made


def _add_rest(root: ET.Element, name: str, low: np.ndarray, high: np.ndarray, top: float, bottom: float, rgba: str) -> list[float] | None:
    if top - bottom < 0.001:
        return None
    world = root.find("worldbody")
    rest = _bodies(root).get(REST_BODY)
    if rest is None:
        rest = ET.SubElement(world, "body", {"name": REST_BODY, "pos": "0 0 0"})
    half = (high[:2] - low[:2]) / 2
    half = np.maximum(half - np.maximum(REST_INSET_M, REST_INSET_SHARE * half), 0.002)
    centre = (low[:2] + high[:2]) / 2
    ET.SubElement(
        rest,
        "geom",
        {"name": f"rest_{name}", "type": "box", "pos": _numbers([centre[0], centre[1], (top + bottom) / 2]), "size": _numbers([half[0], half[1], (top - bottom) / 2]), "rgba": rgba},
    )
    return [float(2 * half[0]), float(2 * half[1]), float(top - bottom)]


def _fill_box(model, data, target: ET.Element, low: np.ndarray, high: np.ndarray, top: float) -> None:
    body = model.body("target").id
    rotation = data.xmat[body].reshape(3, 3)
    centre = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, (low[2] + top) / 2])
    ET.SubElement(
        target,
        "geom",
        {
            "name": FILL_GEOM,
            "type": "box",
            "pos": _numbers(rotation.T @ (centre - data.xpos[body])),
            "quat": _numbers(data.xquat[body] * [1.0, -1.0, -1.0, -1.0] + 0.0, 9),
            "size": _numbers([FILL_SHARE * (high[0] - low[0]) / 2, FILL_SHARE * (high[1] - low[1]) / 2, (top - low[2]) / 2]),
            "rgba": "0 0 0 0",
            "mass": "0",
            "contype": "1",
            "conaffinity": "1",
        },
    )


# ---------------------------------------------------------------- the revision


def _revise(staged: Path, cameras, tracks, masks, times, instruction: str, margin: float, release_surface: bool) -> dict[str, Any]:
    scene = staged / "scene.xml"
    document = scene.read_bytes()
    keep_comments = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True, insert_pis=True))
    root = ET.fromstring(document, parser=keep_comments)

    def reload():
        _write_scene(scene, document, root)
        model, data = load_scene(scene)
        return model, data, body_bounds(model, data)

    model, data = load_scene(scene)
    before = body_bounds(model, data)
    for role in ("moved", "target"):
        if role not in before or role not in _bodies(root):
            raise ValueError(f"the baseline scene needs a top-level body named {role} with geoms")
    names = [name for name in _bodies(root) if name in before]

    def wide(name: str) -> bool:
        low, high = _low_high(before[name])
        return bool(max(high[:2] - low[:2]) > SURFACE_SIDE_M)

    surface = "table" if "table" in names else next((name for name in names if wide(name)), None)
    surface_top = None if surface is None else float(before[surface]["max"][2])
    standing = [name for name in names if surface and name != surface and not wide(name) and abs(before[name]["min"][2] - surface_top) < ON_SURFACE_M]
    evidence: dict[str, Any] = {"schema": SCHEMA, "work_surface": surface, "standing_on_it": standing}

    # 1 and 3: where the tracks put the moved object and the target, and where the object is let go
    series = {role: demo_tracks.triangulated(tracks, cameras, role) for role in ("moved", "target")}
    rest = {role: demo_tracks.rest_points(found["rows"], found["frames"]) if found else None for role, found in series.items()}
    views = tracks.get("views", {})
    moves_sizes = max((demo_tracks.seen_to_move(views[view]["tracks"]["moved"]) for view in VIEWS if "moved" in views.get(view, {}).get("tracks", {})), default=0.0)
    carried = demo_tracks.carried_path(series["moved"]["rows"], series["moved"]["frames"], times) if series["moved"] else {"status": "the object is not tracked in both views"}
    is_carried = moves_sizes >= demo_tracks.MOVES_SIZES and rest["moved"] is not None
    evidence["moved_track"] = {
        "seen_to_move_sizes": moves_sizes,
        "start_m": None if rest["moved"] is None else np.asarray(rest["moved"]["start"]).tolist(),
        "carried_path": carried if is_carried else {"status": "the tracked object is not seen to move" if rest["moved"] is not None else "the two views' rays do not meet at the start"},
    }
    shifts: dict[str, list[float]] = {}
    over = None
    if is_carried:
        move = placement_from_track(rest["moved"], before["moved"], sideways=True)
        if any(move):
            shifts["moved"] = move
        low, high = _low_high(before["moved"])
        placed = (low[:2] + high[:2]) / 2 + np.asarray(move[:2])
        if carried["status"] == "carried":
            over = placed + np.asarray(carried["release_m"][:2]) - np.asarray(rest["moved"]["start"])[:2]
            evidence["release_from"] = "carried path"
        elif seen_steadily(rest["moved"]):
            over = np.asarray(rest["moved"]["end"])[:2]
            evidence["release_from"] = "resting place"
        if over is not None and not wide("target"):
            sideways = target_shift(over, before["target"], rest["moved"]["start"], before["moved"])
            if sideways is not None:
                shifts["target"] = sideways
    if rest["target"] is not None and not wide("target"):
        lift = placement_from_track(rest["target"], before["target"], sideways=False)[2]
        if lift:
            shifts.setdefault("target", [0.0, 0.0, 0.0])[2] = lift
    bodies = _bodies(root)
    for name, move in shifts.items():
        _shift(bodies[name], move)
    evidence["placed"] = shifts

    # clearance margin under the grasp
    lowered = bool(margin > 0 and surface and "moved" in standing)
    if lowered:
        _lower_colliders(model, data, bodies[surface], model.body(surface).id, margin)
    evidence["clearance"] = {"requested_m": margin, "applied": lowered, "reason": None if lowered else ("not requested" if margin <= 0 else "the moved object does not stand on the work surface")}

    # 2: a lying rod with flat sides
    rod = demo_tracks.rod_axis(cameras, {view: masks.get(f"{view}/moved") for view in VIEWS})
    reason = rod_applies(rod, rest["moved"]) if is_carried else "the tracked object is not seen to move"
    evidence["rod"] = {"fit": rod, "kept": reason}
    if reason is None:
        evidence["rod"]["built"] = _rebuild_rod(model, data, bodies["moved"], rod)
        shifts.setdefault("moved", [0.0, 0.0, 0.0])  # set down like any placed object

    changed = bool(shifts) or lowered
    rests: dict[str, list[float]] = {}
    skirts: dict[str, int] = {}
    set_down: dict[str, float] = {}
    if changed:
        model, data, after = reload()
        for name in names:
            if name == surface or wide(name) or (name not in standing and name not in shifts):
                continue
            low, high = _low_high(after[name])
            under, owner = surface_under(model, data, [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]], model.body(name).id)
            free = _is_free(bodies[name])
            if under is None or low[2] - under < 0.001:
                if under is not None and under - low[2] > 0.002 and name in shifts:
                    # placed lower than what is under it: set down on that, at the surface's height before the margin
                    keep = margin if (lowered and free and owner == surface) else 0.0
                    lift = float(under + keep + GAP_M - low[2])
                    _shift(bodies[name], [0.0, 0.0, lift])
                    set_down[name] = lift
                    if keep:
                        model, data, after = reload()
                        made = _add_skirts(model, data, bodies[name], model.body(name).id, keep - GAP_M)
                        if made:
                            skirts[name] = made
                continue
            if lowered and free and low[2] - under <= margin + ON_SURFACE_M:
                made = _add_skirts(model, data, bodies[name], model.body(name).id, float(low[2] - under - GAP_M))
                if made:
                    skirts[name] = made
                continue
            if not free or name not in shifts:
                continue  # a fixed body keeps its height by itself; a body that was not placed stays as the baseline has it
            if low[2] - under <= ON_SURFACE_M:  # placed a little above what is under it: set down
                lift = float(under + GAP_M - low[2])
                _shift(bodies[name], [0.0, 0.0, lift])
                set_down[name] = lift
                continue
            rgba = next((geom.get("rgba") for geom in bodies[surface].iter("geom") if geom.get("rgba")), ".6 .6 .6 1") if surface else ".6 .6 .6 1"
            made_rest = _add_rest(root, name, low, high, float(low[2] - GAP_M), under, rgba)
            if made_rest:
                rests[name] = made_rest
        model, data, after = reload()
    else:
        after = before
    evidence.update(skirts=skirts, rests_m=rests, set_down_m=set_down)

    # the release: the rim of a narrow target, and the opt-in release surface
    release: dict[str, Any] = {"surface_requested": release_surface}
    target = bodies["target"]
    low, high = _low_high(after["target"])
    fixed = not _is_free(target)
    inside = bool(_INSIDE.search(instruction.lower()))
    if not wide("target"):
        if carried["status"] == "carried" and is_carried and over is not None:
            predicted = float(after["moved"]["min"][2] + carried["rise_m"])
            release["predicted_bottom_m"] = predicted
            excess = float(high[2]) - (predicted - PASS_OVER_M)
            if fixed and max(high[:2] - low[:2]) < NARROW_M and RIM_MIN_M < excess < min(RIM_MAX_M, RIM_MAX_SHARE * float(high[2] - low[2])):
                _shift(target, [0.0, 0.0, -excess])
                model, data, after = reload()
                low, high = _low_high(after["target"])
                release["rim_lowered_m"] = excess
                changed = True
            if release_surface and inside:
                old = [geom for geom in target.findall("geom") if geom.get("name") == FILL_GEOM]
                for geom in old:
                    target.remove(geom)
                model, data, after = reload()
                low, high = _low_high(after["target"])
                under, owner = surface_under(model, data, [over[0], over[1], high[2]], model.body("moved").id)
                over_outline = bool(low[0] <= over[0] <= high[0] and low[1] <= over[1] <= high[1])
                if owner != "target" and not over_outline:
                    for geom in old:
                        target.append(geom)
                    release["surface_kept"] = "the release is not over the target"
                else:
                    if owner != "target":  # inside the outline, above what the target stands in: the fill starts from the target's bottom
                        under = max(float(under) if under is not None else float(low[2]), float(low[2]))
                    top = min(predicted - SURFACE_BELOW_M, float(high[2]) - RIM_ABOVE_M)
                    if top - under < FILL_MIN_M:
                        release["surface_kept"] = "the target's own surface is already at or above the release"
                    else:
                        _fill_box(model, data, target, low, high, top)
                        release["surface_top_m"] = top
                        changed = True
                    changed = changed or bool(old)
                model, data, after = reload()
            elif release_surface:
                release["surface_kept"] = "instruction has no in, into or inside"
        elif release_surface and inside and fixed and max(high[:2] - low[:2]) < NARROW_M:
            if any(geom.get("name") == FILL_GEOM for geom in target.findall("geom")):
                release["surface_kept"] = "no carried path (the earlier fill stays)"
            elif float(high[2]) - NO_PATH_BELOW_RIM_M - float(low[2]) >= FILL_MIN_M:
                _fill_box(model, data, target, low, high, float(high[2]) - NO_PATH_BELOW_RIM_M)
                release["surface_top_m"] = float(high[2]) - NO_PATH_BELOW_RIM_M
                release["surface_from"] = "no carried path: 20 mm under the rim of a narrow container"
                model, data, after = reload()
                changed = True
        elif release_surface:
            release["surface_kept"] = "no carried path"
    else:
        release["surface_kept"] = "target is a work surface"
    evidence["release"] = release

    if changed:
        import mujoco

        _write_scene(scene, document, root)
        model, data = load_scene(scene)
        for role in ("moved", "target"):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, role)
            if body < 0 or model.body_parentid[body] != 0 or (model.body_parentid == body).any():
                raise ValueError(f"{role} must be a top-level body without child bodies")
        if rests:
            manifest_file = staged / "objects.json"
            manifest = json.loads(manifest_file.read_bytes())
            if not any(entry.get("id") == REST_BODY for entry in manifest["objects"]):
                manifest["objects"].append({"id": REST_BODY, "label": "support surface"})
                manifest_file.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    else:
        scene.write_bytes(document)
    evidence["state"] = "revised" if changed else "original"
    return evidence


def reconstruct(
    inputs: Path,
    baseline: Path,
    output: Path,
    *,
    tracks: Path | Mapping[str, Any],
    masks: Path | Mapping[str, Any] | None = None,
    clearance_margin_m: float = 0.0,
    release_surface: bool = False,
) -> dict[str, Any]:
    """Write the revised, load-tested submission atomically to a new directory and return its evidence.

    `tracks` is a `demo-tracks.json`, the folder holding one, or the loaded mapping. `masks` is a
    mask archive, a mapping of `VIEW/ROLE` to arrays, or None for the `demo-masks.npz` beside the
    tracks (no rod is built without masks of the moved object).
    """
    inputs, baseline, output = (Path(p).resolve() for p in (inputs, baseline, output))
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(baseline) or output.is_relative_to(inputs):
        raise ValueError("output must be outside the input and baseline directories")
    if clearance_margin_m < 0:
        raise ValueError("the clearance margin cannot be negative")
    cameras = read_cameras(inputs)
    if not isinstance(tracks, Mapping):
        tracks_path = Path(tracks)
        if masks is None:
            beside = (tracks_path if tracks_path.is_dir() else tracks_path.parent) / demo_tracks.MASKS_FILE
            masks = beside if beside.is_file() else {}
        tracks = demo_tracks.load(tracks_path)
    if masks is None:
        masks = {}
    elif not isinstance(masks, Mapping):
        masks = load_masks(Path(masks))
    first = tracks.get("views", {}).get(VIEWS[0])
    times = demo_tracks.frame_times(inputs, first) if first else []
    instruction_file = inputs / "instruction.txt"
    instruction = instruction_file.read_text(encoding="utf-8") if instruction_file.is_file() else ""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".demo-handling-", dir=output.parent) as scratch:
        staged = Path(scratch) / "submission"
        shutil.copytree(baseline, staged)
        evidence = _revise(staged, cameras, tracks, masks, times, instruction, float(clearance_margin_m), release_surface)
        (staged / EVIDENCE_FILE).write_text(json.dumps(evidence, indent=2, allow_nan=False, default=_plain) + "\n", encoding="utf-8")
        staged.rename(output)
    return evidence


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "baseline", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--tracks", type=Path, required=True, help="demo-tracks.json, or the folder that holds it")
    parser.add_argument("--masks", type=Path, help="first-frame masks keyed VIEW/ROLE; default: demo-masks.npz beside the tracks")
    parser.add_argument("--clearance-margin", type=float, default=0.0, metavar="MM", help="lower the work surface under the grasp by this margin")
    parser.add_argument("--release-surface", action="store_true", help="accommodate the release-height rule")
    args = parser.parse_args()
    record = reconstruct(
        args.input, args.baseline, args.output, tracks=args.tracks, masks=args.masks, clearance_margin_m=args.clearance_margin / 1e3, release_surface=args.release_surface
    )
    print(json.dumps(record, allow_nan=False, default=_plain))
