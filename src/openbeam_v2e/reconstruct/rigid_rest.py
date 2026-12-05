# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Estimate a gravity-supported pose for a rigid solid reconstructed as cuboids."""

from itertools import product
from math import acos, degrees, dist
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull


def _parse(xml):
    root = ET.fromstring(xml)
    if root.tag != "mujoco" or sorted(n.tag for n in root) not in (
        ["worldbody"], ["option", "worldbody"]
    ):
        raise ValueError("expected a standalone world with one free body")
    world = root.find("worldbody")
    if sorted(n.tag for n in world) != ["body", "geom"]:
        raise ValueError("expected a plane and one free body")
    body = world.find("body")
    if set(body.attrib) - {"name"}:
        raise ValueError("the body's pose and dynamics must be unspecified")
    joints = body.findall("freejoint")
    boxes = body.findall("geom")
    if len(joints) != 1 or set(joints[0].attrib) - {"name"} or len(body) != len(boxes) + 1:
        raise ValueError("expected one free joint and contact boxes")
    if not boxes or any(box.get("type") != "box" for box in boxes):
        raise ValueError("each occupied section must be a box")
    if world.find("geom").get("type") != "plane":
        raise ValueError("expected a horizontal support plane")
    if any(len(n) for n in root.iter() if n.tag in {"option", "freejoint", "geom"}):
        raise ValueError("nested directives in physics or geometry are unsupported")
    option = root.find("option")
    if option is not None and set(option.attrib) - {"timestep", "integrator", "gravity"}:
        raise ValueError("only gravity, timestep and integrator may be supplied")
    return root, body


def _vertices(model):
    if (
        model.nbody != 2
        or not np.array_equal(model.opt.gravity, [0, 0, -9.81])
        or model.geom_pos[0, 2] != 0
        or not np.all(model.geom_quat == [1, 0, 0, 0])
    ):
        raise ValueError("expected standard gravity, floor at zero and axis-aligned boxes")
    collide = (model.geom_contype[0] & model.geom_conaffinity[1:]) | (
        model.geom_conaffinity[0] & model.geom_contype[1:]
    )
    if not np.all(collide) or np.any(model.geom_margin) or np.any(model.geom_gap):
        raise ValueError("the floor must contact the actual surfaces of all boxes")
    center = model.geom_pos[1:]
    size = model.geom_size[1:]
    if not np.isfinite([center, size]).all() or np.any(size <= 1e-7):
        raise ValueError("expected finite boxes above the 0.1 micrometre join tolerance")

    # Search face neighbours using one row at a time to avoid a dense pair matrix.
    lower, upper = center - size, center + size
    pending = [0]
    seen = np.zeros(len(center), dtype=bool)
    seen[0] = True
    while pending:
        i = pending.pop()
        overlap = np.minimum(upper, upper[i]) - np.maximum(lower, lower[i])
        axes = np.sum(overlap > 1e-7, axis=1)
        axes[i] = 0
        if np.any(axes == 3):
            raise ValueError("occupied boxes overlap")
        joins = ~seen & (axes == 2) & np.all(overlap >= -1e-7, axis=1)
        pending.extend(np.flatnonzero(joins))
        seen |= joins
    if not seen.all():
        raise ValueError("the solid must be connected across box faces")
    signs = np.array(list(product((-1, 1), repeat=3)))
    return (center[:, None] + signs * size[:, None]).reshape(-1, 3)


def _angle(a, b):
    return degrees(2 * acos(min(1, abs(float(a @ b)))))


def _replay(model, seconds):
    import mujoco

    data = mujoco.MjData(model)
    initial = data.qpos.copy()
    drift = tilt = penetration = speed = spin = 0.0
    touching = True
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
        drift = max(drift, dist(initial[:3], data.qpos[:3]))
        tilt = max(tilt, _angle(initial[3:], data.qpos[3:]))
        if data.ncon:
            penetration = max(penetration, -float(data.contact.dist.min()))
        if data.time >= seconds - 0.25:
            touching = touching and data.ncon > 0
            speed = max(speed, float(np.linalg.norm(data.qvel[:3])))
            spin = max(spin, float(np.linalg.norm(data.qvel[3:])))
    mujoco.mj_forward(model, data)
    if (
        data.warning.number.any()
        or not np.isfinite(data.qpos).all()
        or not np.isfinite(data.qvel).all()
        or abs(data.time - seconds) > model.opt.timestep
    ):
        raise ValueError("passive replay failed")
    return data, {
        "duration_s": data.time,
        "max_drift_m": drift,
        "max_rotation_deg": tilt,
        "final_rotation_deg": _angle(initial[3:], data.qpos[3:]),
        "penetration_m": penetration,
        "contact_at_rest": touching,
        "quiet_speed_m_s": speed,
        "quiet_spin_rad_s": spin,
        "supported": touching and speed <= 0.01 and spin <= 0.1,
    }


def settle_inferred_compound(xml: str) -> tuple[bytes | None, dict]:
    """Return replacement MJCF and evidence, or None and an abstention reason.

    Use only when the observation leaves orientation free. The horizontal mass
    centre stays fixed. An explicit pose or an unsupported model raises ValueError.
    Requires MuJoCo from the demo-workspace extra.
    """
    import mujoco

    root, body = _parse(xml)
    model = mujoco.MjModel.from_xml_string(xml)
    if not 0.0001 <= model.opt.timestep <= 0.004:
        raise ValueError("expected a 0.1 to 4 ms passive timestep")
    points = _vertices(model)
    com = model.body_ipos[1]
    floor = float(points[:, 2].min())
    footprint = points[points[:, 2] <= floor + 1e-7, :2]
    planes = ConvexHull(footprint).equations
    margin = -float((planes @ [*com[:2], 1]).max())
    evidence = {"clearance_m": floor, "support_margin_m": margin}
    if floor < -1e-6:
        return None, dict(evidence, reason="initial geometry penetrates the plane")

    settled, first = _replay(model, 3)
    evidence["original"] = first
    if not first["supported"] or first["final_rotation_deg"] <= 5:
        return None, dict(evidence, reason="no clear topple to quiet contact")

    model.opt.timestep *= 0.5
    repeat, second = _replay(model, 3)
    difference = _angle(settled.qpos[3:], repeat.qpos[3:])
    evidence.update(independent=second, orientation_disagreement_deg=difference)
    if not second["supported"] or second["final_rotation_deg"] <= 5 or difference >= 5:
        return None, dict(evidence, reason="passive orientation is timestep dependent")

    rotation = settled.xmat[1].reshape(3, 3)
    xy = (com - rotation @ com)[:2]
    height = -float((points @ rotation[2]).min())
    body.set("pos", " ".join(f"{v:.17g}" for v in [*xy, height]))
    body.set("quat", " ".join(f"{v:.17g}" for v in settled.xquat[1]))
    revised = ET.tostring(root, encoding="utf8", xml_declaration=True)
    placed = mujoco.MjModel.from_xml_string(revised.decode())
    start = mujoco.MjData(placed)
    mujoco.mj_forward(placed, start)
    gap = float((start.xpos[1, 2] + points @ start.xmat[1].reshape(3, 3)[2]).min())
    _, trial = _replay(placed, 2)
    evidence.update(corrected=trial, placement=start.qpos.tolist(), initial_gap_m=gap)
    if (
        dist(start.xipos[1, :2], com[:2]) > 1e-9
        or abs(gap) > 1e-6
        or not trial["supported"]
        or trial["max_drift_m"] > 0.001
        or trial["max_rotation_deg"] >= 1
        or trial["penetration_m"] > 0.001
    ):
        return None, dict(evidence, reason="rest replay exceeds tolerances")
    return revised, dict(evidence, reason="gravity rest")
