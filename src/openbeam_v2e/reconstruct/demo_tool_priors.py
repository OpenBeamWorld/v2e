# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Reconstruct an occluded pen, marker or glue stick using visible cues and explicit physical priors."""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np

from ._demo_tool_hypotheses import PRIORS, camera_frames, evidence, propose


def _vec(values):
    return " ".join(format(float(x), ".9g") for x in values)


def _values(element, attribute, count, default=""):
    values = np.asarray(element.get(attribute, default).split(), dtype=float)
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"Expected {count} finite values in {attribute}")
    return values


def _original(tree):
    body = tree.find("worldbody/body[@name='moved']")
    if body is None or len(body.findall("geom")) != 1 or body.find("freejoint") is None:
        raise ValueError("Expected one free moving tool in the source reconstruction")
    geom = body.find("geom")
    if geom.get("type") != "capsule" or geom.get("name") != "moved_body":
        raise ValueError("Expected an observation-authored moved_body capsule")
    center = _values(body, "pos", 3)
    angles = _values(body, "euler", 3, "0 0 0")
    if np.any(angles[:2]) or "quat" in body.attrib:
        raise ValueError("Expected a horizontal rod in the prior reconstruction")
    compiler = tree.find("compiler")
    yaw = angles[2] if compiler is not None and compiler.get("angle") == "radian" else np.deg2rad(angles[2])
    axis = np.array([np.cos(yaw), np.sin(yaw), 0])
    ends = _values(geom, "fromto", 6).reshape(2, 3)
    radius = _values(geom, "size", 1)[0]
    if radius <= 0 or np.any(ends[:, 1:]) or np.linalg.norm(ends.sum(axis=0)) > 0.00001:
        raise ValueError("Expected a centred capsule with endpoints on its local X axis")
    return "original", center, axis, float(np.linalg.norm(ends[1] - ends[0]) + 2 * radius), radius, 0


def _source_box(tree):
    body = tree.find("worldbody/body[@name='source']")
    if body is None:
        return None
    floor = body.find("geom[@name='source_floor']")
    wall_x = body.find("geom[@name='source_xlow']")
    wall_y = body.find("geom[@name='source_ylow']")
    if any(part is None for part in (floor, wall_x, wall_y)):
        return None
    center = _values(body, "pos", 3)
    floor_top = center[2] + _values(floor, "pos", 3)[2] + _values(floor, "size", 3)[2]
    x_pos, x_size = _values(wall_x, "pos", 3), _values(wall_x, "size", 3)
    y_pos, y_size = _values(wall_y, "pos", 3), _values(wall_y, "size", 3)
    rim_top = center[2] + x_pos[2] + x_size[2]
    angles = _values(body, "euler", 3, "0 0 0")
    compiler = tree.find("compiler")
    yaw = angles[2] if compiler is not None and compiler.get("angle") == "radian" else np.deg2rad(angles[2])
    if np.any(angles[:2]) or "quat" in body.attrib:
        return None
    return center[:2], floor_top, rim_top, abs(x_pos[0]) - x_size[0], abs(y_pos[1]) - y_size[1], yaw


def _reshape(tree, hypothesis, family):
    mode, center, axis, length, radius, _ = hypothesis
    body = tree.find("worldbody/body[@name='moved']")
    geom = body.find("geom")
    body.attrib.pop("euler", None)
    body.attrib.pop("quat", None)
    body.set("pos", _vec(center))
    flat_ends = family == "glue stick" or mode.startswith("standing")
    geom.set("type", "cylinder" if flat_ends else "capsule")
    geom.set("size", _vec([radius]))
    half_span = length / 2 if flat_ends else length / 2 - radius
    geom.set("fromto", _vec(np.r_[-half_span * axis, half_span * axis]))


def _passive(scene, source):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body, geom = model.body("moved").id, model.geom("moved_body").id
    center = data.xpos[body].copy()
    axis = data.geom_xmat[geom].reshape(3, 3)[:, 2].copy()
    for _ in range(math.ceil(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    final_center = data.xpos[body].copy()
    final_axis = data.geom_xmat[geom].reshape(3, 3)[:, 2]
    drift = float(np.linalg.norm(final_center - center))
    tilt = float(np.degrees(np.arccos(np.clip(abs(axis @ final_axis), -1, 1))))
    joint = model.body_jntadr[body]
    dof = model.jnt_dofadr[joint]
    speed = float(np.linalg.norm(data.qvel[dof : dof + 3]))
    finite = (
        np.isfinite(data.qpos).all()
        and np.isfinite(data.qvel).all()
        and not any(w.number for w in data.warning)
    )
    contacts = set()
    for point in data.contact:
        if geom in point.geom:
            other = point.geom[0] if point.geom[1] == geom else point.geom[1]
            contacts.add(model.body(model.geom_bodyid[other]).name)
    supported = "source" in contacts if source is not None else bool(contacts)
    passed = (
        finite
        and supported
        and speed < 0.085
        and drift < (0.060 if source else 0.029)
        and tilt < (36 if source else 18)
    )
    return {
        "passed": bool(passed),
        "finite": bool(finite),
        "contact_bodies": sorted(contacts),
        "centroid_drift_m": drift,
        "axis_change_deg": tilt,
        "settled_speed_mps": speed,
        "settled_center_m": final_center.tolist(),
    }


def _rank(candidates, scores, family, seed, source):
    average = 0.55 * scores.mean(axis=0) + 0.45 * scores.min(axis=0)
    ranks = average[0] + np.array([candidate[-1] for candidate in candidates])
    selected = []
    for i in np.argsort(-ranks[:-1]):
        mode, center, axis, length, radius, _ = candidates[i]
        if scores[:, 1, i].min() < 0.09 or (scores[:, 1, i] - scores[:, 0, i]).min() < -0.17:
            continue
        if average[1, i] + 0.12 < average[1, -1]:
            continue
        distinct = all(
            np.linalg.norm(center - candidates[j][1]) > 0.008
            or abs(axis @ candidates[j][2]) < 0.9848
            or abs(length - candidates[j][3]) > 0.014
            or abs(radius - candidates[j][4]) > 0.001
            or mode != candidates[j][0]
            for j in selected
        )
        if distinct:
            selected.append(i)
        if len(selected) == 10:
            break
    if selected:
        return selected, "two_camera_source_ranking"

    nominal, radius, *_ = PRIORS[family]
    old_axis = candidates[-1][2]

    def prior_cost(i):
        _, center, axis, length, r, _ = candidates[i]
        orientation = 0.001 * (1 - abs(axis @ old_axis)) if source is None else 0
        return (
            0.55 * np.linalg.norm(center[:2] - seed[:2])
            + abs(length - nominal)
            + 3 * abs(r - radius)
            + orientation
            - 0.008 * average[0, i]
        )

    supported = [i for i, row in enumerate(candidates[:-1]) if source is not None or row[0] == "horizontal"]
    return sorted(supported, key=prior_cost)[:4], "class_and_support_prior"


def _apply(inputs, prior, staged):
    geometry = json.loads((prior / "geometry.json").read_bytes())
    objects = json.loads((staged / "objects.json").read_bytes())["objects"]
    moved = next((item for item in objects if item["id"] == "moved"), None)
    word = re.search(r"\b(glue stick|marker|pen)\b", moved["label"].lower()) if moved else None
    if not word or (geometry.get("moved") or {}).get("shape") != "rod":
        return {"state": "original", "reason": "outside supported moving tool classes"}
    family = word[1]
    tree = ET.parse(staged / "scene.xml")
    original = _original(tree)
    source = _source_box(tree)
    if geometry.get("source") and source is None:
        return {"state": "original", "reason": "source receptacle has no measured floor and sidewalls"}
    views = camera_frames(inputs)
    candidates = propose(family, geometry, source)
    candidates.append(original)
    scores, motion, edges = evidence(candidates, views, moved["label"], geometry["moved"]["rgb"])
    seed = np.array(geometry["moved"]["measured_geometry"]["centre"])
    selected, method = _rank(candidates, scores, family, seed, source)
    result = {
        "state": "original",
        "reason": "passive or source support unavailable",
        "selection": method,
        "class_prior": {"length_m": PRIORS[family][0], "radius_m": PRIORS[family][1]},
        "source_frames": [v["indices"] for v in views],
        "candidate_count": len(candidates) - 1,
        "prior_fit_camera_scores": scores[:, 0, -1].tolist(),
        "prior_held_camera_scores": scores[:, 1, -1].tolist(),
        "attempts": [],
    }
    for i in selected:
        mode, center, axis, length, radius, _ = candidates[i]
        shape = copy.deepcopy(tree)
        _reshape(shape, candidates[i], family)
        shape.write(staged / "scene.xml", encoding="utf-8", xml_declaration=True)
        check = _passive(staged / "scene.xml", source)
        attempt = {
            "mode": mode,
            "centre_m": center.tolist(),
            "axis": axis.tolist(),
            "length_m": length,
            "radius_m": radius,
            "fit_camera_scores": scores[:, 0, i].tolist(),
            "held_camera_scores": scores[:, 1, i].tolist(),
            "held_motion": motion[:, 1, i].tolist(),
            "held_edge": edges[:, 1, i].tolist(),
            "passive": check,
        }
        result["attempts"].append(attempt)
        if check["passed"]:
            result.update(state="revised", reason="physically supported tool", selected=attempt)
            break
    return result


def _place_marked_cylinder(inputs, scene, prompt):
    """Locate an existing cylinder from the centre of one end and its projected shaft in two views."""
    import mujoco
    from scipy.spatial.transform import Rotation

    from .cuboid_comparison import _points
    from .demo_placement import closest_approach
    from .demo_tracks import ROD_MEET_DEG
    from .round_vessel import _video_frames

    tree = ET.parse(scene)
    body = tree.find("./worldbody/body[@name='moved']")
    # Rotating the single geom also rotates its inferred inertia. An explicit inertia or
    # attached geoms would require the same rigid transform.
    if body is None or sorted(e.tag for e in body) not in (["freejoint", "geom"], ["geom", "joint"]):
        raise ValueError("End-face placement requires a single free cylinder with inferred inertia")
    geom = body.find("geom")
    # Resolve MJCF classes, collision masks and body orientation using the static model.
    spec = mujoco.MjSpec.from_file(str(scene))
    # Leave XML-local endpoints in the authored frame during this inspection.
    spec.compiler.alignfree = False
    spec.body("moved").joints[0].align = mujoco.mjtAlignFree.mjALIGNFREE_FALSE
    model = spec.compile()
    moved = model.body("moved").id
    if model.body_geomnum[moved] != 1 or model.jnt_type[model.body_jntadr[moved]] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("End-face placement requires a free body with one collision geometry")
    index = model.body_geomadr[moved]
    collision_enabled = (model.geom_contype[index] or model.geom_conaffinity[index]
                         or index in model.pair_geom1 or index in model.pair_geom2)
    if (model.geom_type[index] != mujoco.mjtGeom.mjGEOM_CYLINDER
            or not collision_enabled or "fromto" not in geom.attrib):
        raise ValueError("Mark the flat end face of a colliding cylinder defined by fromto")
    body_rotation = Rotation.from_quat(np.roll(model.body_quat[moved], -1))
    ends = _values(geom, "fromto", 6).reshape(2, 3)
    radius = float(model.geom_size[index, 0])
    half_length = np.linalg.norm(ends[1] - ends[0]) / 2
    if radius <= 0 or half_length <= 0:
        raise ValueError("Cylinder dimensions must be positive")

    rays, shaft_rays, planes, tangents, cap_neighbors, frames = [], [], [], [], [], {}
    for view, projection, origin, size, indices, _ in _video_frames(inputs, (0.,)):
        mark = prompt[view]
        if type(mark.get("frame")) is not int or mark["frame"] != indices[0]:
            raise ValueError(f"{view} landmarks must come from synchronized frame {indices[0]}")
        pixels = _points([mark["cap"], mark["shaft"]], 2, view, count=2)
        if np.any(pixels < 0) or np.any(pixels >= size) or np.linalg.norm(pixels[1] - pixels[0]) < 5:
            raise ValueError(f"{view} requires two distinct landmarks inside the image")
        neighbors = pixels[0] + np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
        points = np.vstack((pixels, neighbors))
        headings = np.linalg.solve(projection[:, :3], np.column_stack([points, np.ones(len(points))]).T).T
        cap, shaft, *adjacent = headings / np.linalg.norm(headings, axis=1)[:, None]
        plane = np.cross(cap, shaft)
        planes.append(plane / np.linalg.norm(plane))
        rays.append((origin, cap))
        cap_neighbors.append(adjacent)
        shaft_rays.append((origin, shaft, projection[2]))
        tangents.append(shaft - (shaft @ cap) * cap)
        frames[view] = indices[0]

    meet = closest_approach(*rays[0], *rays[1])
    direction = np.cross(*planes)
    magnitude = np.linalg.norm(direction)
    if (meet is None or meet[1] > radius or magnitude < np.sin(np.radians(ROD_MEET_DEG))
            or any((meet[0] - origin) @ ray <= 0 for origin, ray in rays)):
        return {"state": "original", "reason": "the two views do not constrain the same end face and shaft"}
    sensitivity = 0.
    for i, alternatives in enumerate(cap_neighbors):
        for ray in alternatives:
            shifted = closest_approach(rays[i][0], ray, *rays[1 - i])
            displacement = math.inf if shifted is None else float(np.linalg.norm(shifted[0] - meet[0]))
            if displacement > radius:
                return {"state": "original", "reason": "a one-pixel shift cannot localize the cap within its radius"}
            sensitivity = max(sensitivity, displacement)
    direction /= magnitude
    # Choose the sign pointing from the annotated end into the cylinder in *both* cameras.
    signs = np.sign(np.asarray(tangents) @ direction)
    if signs[0] == 0 or signs[0] != signs[1]:
        return {"state": "original", "reason": "the shaft marks point to opposite ends"}
    inward = signs[0] * direction
    far_end = meet[0] + 2 * half_length * inward
    for origin, shaft, depth in shaft_rays:
        # The two shaft annotations can refer to different points, but each ray must
        # pass within the physical radius of the finite centreline in front of the camera.
        segment = np.column_stack((inward, -shaft))
        distance, along_ray = np.linalg.lstsq(segment, origin - meet[0], rcond=None)[0]
        nearest = meet[0] + np.clip(distance, 0, 2 * half_length) * inward
        delta = nearest - origin
        if (depth @ np.r_[far_end, 1] <= 0 or along_ray <= 0
                or np.linalg.norm(delta - (delta @ shaft) * shaft) > radius):
            return {"state": "original", "reason": "a shaft landmark falls outside the cylinder"}
    midpoint = ends.mean(axis=0)
    local_span = half_length * body_rotation.inv().apply(inward)
    body.set("pos", _vec(meet[0] + half_length * inward - body_rotation.apply(midpoint)))
    geom.set("fromto", _vec(np.r_[midpoint + local_span, midpoint - local_span]))
    tree.write(scene, encoding="utf-8", xml_declaration=True)
    return {"state": "revised", "reason": "cylinder pose from observed end face and shaft",
            "frames": frames, "end_face_m": meet[0].tolist(), "inward_axis": inward.tolist(),
            "end_face_ray_gap_m": meet[1], "one_pixel_displacement_m": sensitivity,
            "length_m": 2 * half_length, "radius_m": radius}


def reconstruct(inputs: Path, prior: Path, output: Path, *, banded_prompt=None, leaning_prompt=None,
                cylinder_pose_prompt=None) -> dict:
    """Write a supported source-conditioned tool or a byte-identical copy of the original package."""
    inputs, prior, output = (Path(p).resolve() for p in (inputs, prior, output))
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(inputs) or output.is_relative_to(prior):
        raise ValueError("output must be outside the inputs and prior reconstruction")
    if sum(p is not None for p in (banded_prompt, leaning_prompt, cylinder_pose_prompt)) > 1:
        raise ValueError("Choose one starting support or pose for the tool")
    baseline = prior / "submission"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".demo-tool-priors-") as work:
        staged = Path(work) / "submission"
        shutil.copytree(baseline, staged)
        if cylinder_pose_prompt is not None:
            result = _place_marked_cylinder(inputs, staged / "scene.xml", cylinder_pose_prompt)
        elif leaning_prompt is not None:
            from ._leaning_tool import refine_holder

            result = refine_holder(inputs, staged / "scene.xml", leaning_prompt)
        elif banded_prompt is None:
            result = _apply(inputs, prior, staged)
        else:
            from ._banded_tool import refine_sections

            result = refine_sections(inputs, staged / "scene.xml", banded_prompt)
        if result["state"] == "original":
            shutil.copyfile(baseline / "scene.xml", staged / "scene.xml")
        staged.rename(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "prior", "output"):
        parser.add_argument(name, type=Path)
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--banded-prompt", type=Path, help="Two-view cap and barrel outlines in JSON")
    prompts.add_argument("--leaning-prompt", type=Path, help="Two-view mug or bowl and tool landmarks in JSON")
    prompts.add_argument("--cylinder-pose-prompt", type=Path, help="Two-view end-face and shaft landmarks in JSON")
    args = parser.parse_args()
    prompt = json.loads(args.banded_prompt.read_bytes()) if args.banded_prompt else None
    leaning = json.loads(args.leaning_prompt.read_bytes()) if args.leaning_prompt else None
    pose = json.loads(args.cylinder_pose_prompt.read_bytes()) if args.cylinder_pose_prompt else None
    result = reconstruct(args.inputs, args.prior, args.output, banded_prompt=prompt, leaning_prompt=leaning,
                         cylinder_pose_prompt=pose)
    print(json.dumps(result, allow_nan=False))
