# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Open a rigid receiver's measured box envelope when a filmed transfer goes inside it."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np


def _destination(instruction):
    words = " ".join(instruction.lower().strip(" .").split())
    if re.search(r"\b(?:not|never|closed|sealed|lidded|lid)\b|n't\b", words):
        return None
    placements = list(re.finditer(r"\b(?:put|place|drop|set|deposit|insert|transfer|move)\b", words))
    if not placements:
        return None
    rest = words[placements[-1].end():]
    relation = re.search(r"\b(onto|on top of|on|into|inside(?: of)?|in)\s+(.*)", rest)
    if relation and re.match(r"the (left|right)\b", relation[2]):
        relation = re.search(r"\b(onto|on top of|on|into|inside(?: of)?|in)\s+(.*)", relation[2])
    if not relation or relation[1] not in {"in", "into", "inside", "inside of"}:
        return None
    noun = re.split(r"\b(?:on(?: top of)?|inside|with|in|next to|to the (?:left|right) of)\s+", relation[2], maxsplit=1)[0].strip(" ,.")
    if re.search(r"\b(box|crate|utensil holder|cutlery holder)\b", noun):
        return noun
    return None


def _vector(text, size):
    values = np.asarray(text.split(), dtype=float)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError("Expected a finite vector with %d values" % size)
    return values


def _format(values):
    return " ".join(format(float(v), ".9g") for v in values)


def _open_box(body, original, half):
    x, y, z = half
    thickness = float(np.clip(.045 * 2 * min(x, y), .0018, .005))
    common = {k: v for k, v in original.attrib.items() if k not in {"name", "type", "size", "pos"}}
    # A thin wall must resist a normal drop at a 2 ms simulation step.
    common.update(solref=".006 1", priority="1")
    body.remove(original)

    def box(name, size, position):
        ET.SubElement(body, "geom", name=name, type="box", size=_format(size), pos=_format(position), **common)

    box("target_observed_floor", [x, y, thickness / 2], [0, 0, -z + thickness / 2])
    for sign, suffix in ((-1, "minus"), (1, "plus")):
        box("target_observed_x_" + suffix, [thickness / 2, y, z], [sign * (x - thickness / 2), 0, 0])
        box("target_observed_y_" + suffix, [x - thickness, thickness / 2, z], [0, sign * (y - thickness / 2), 0])
    return thickness


def _check(scene, half, thickness):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    target = model.body("target").id
    moved = model.body("moved").id
    center = data.xpos[target].copy()
    rotation = data.xmat[target].reshape(3, 3).copy()
    gauges = []

    def ray(point, direction, expected, names):
        geom = np.array([-1], dtype=np.int32)
        distance = mujoco.mj_ray(model, data, center + rotation @ point, rotation @ direction,
                                 None, 1, moved, geom)
        name = model.geom(geom[0]).name if geom[0] >= 0 else None
        gauges.append({"geom": name, "distance_m": float(distance), "expected_m": float(expected),
                       "passed": bool(name in names and abs(distance - expected) < .0008)})

    for x, y in ((0, 0), (.5, .5), (-.5, .5), (.5, -.5), (-.5, -.5)):
        ray([x * half[0], y * half[1], half[2] + .009], [0., 0., -1.],
            2 * half[2] + .009 - thickness, {"target_observed_floor"})
    for axis, label in ((0, "x"), (1, "y")):
        for sign, suffix in ((1, "plus"), (-1, "minus")):
            direction = np.zeros(3)
            direction[axis] = sign
            ray([0., 0., 0.], direction, half[axis] - thickness, {"target_observed_" + label + "_" + suffix})
    for _ in range(int(np.ceil(.5 / model.opt.timestep))):
        mujoco.mj_step(model, data)
    finite = np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all() and not any(w.number for w in data.warning)
    return {"gauges": gauges, "finite": bool(finite), "passed": bool(finite and all(g["passed"] for g in gauges))}


def _revise(instruction, prior, staged):
    destination = _destination(instruction)
    if destination is None:
        return {"state": "original", "reason": "no named box or holder receiving an insertion"}
    geometry = json.loads((prior / "geometry.json").read_bytes()).get("target")
    if not geometry or geometry.get("shape") != "box":
        return {"state": "original", "reason": "receiver has no measured solid box"}
    manifest = json.loads((staged / "objects.json").read_bytes())
    targets = [v["label"] for v in manifest["objects"] if v["id"] == "target"]
    if len(targets) != 1 or re.sub(r"^(?:in|inside|into) ", "", targets[0].lower()) != destination:
        return {"state": "original", "reason": "manifest and instruction identify different targets"}
    scene = ET.parse(staged / "scene.xml")
    body = scene.find("worldbody/body[@name='target']")
    geoms = [] if body is None else body.findall("geom")
    if (len(geoms) != 1 or geoms[0].get("type") != "box" or body.find("body") is not None
            or body.find("joint") is not None or body.find("freejoint") is not None
            or any(k in geoms[0].attrib for k in ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis", "fromto", "mass"))
            or any(k in body.attrib for k in ("quat", "axisangle", "xyaxes", "zaxis"))):
        return {"state": "original", "reason": "receiver requires a fixed upright box envelope"}
    half = _vector(geoms[0].get("size", ""), 3)
    peak = geometry.get("measured_geometry", {}).get("peak_support")
    if (peak is None or not np.isfinite(peak) or peak < .10 or 2 * min(half[:2]) < .025
            or 2 * max(half[:2]) > .52 or not .010 <= 2 * half[2] <= .27):
        return {"state": "original", "reason": "exterior dimensions or image support are insufficient"}
    center = _vector(body.get("pos", "0 0 0"), 3)
    rotation = _vector(body.get("euler", "0 0 0"), 3)
    if rotation[0] or rotation[1]:
        return {"state": "original", "reason": "observed receiver is tilted"}
    compiler = scene.find("compiler")
    yaw = rotation[2] if compiler is not None and compiler.get("angle") == "radian" else np.deg2rad(rotation[2])
    co, si = np.cos(yaw), np.sin(yaw)
    to_local = np.array([[co, si], [-si, co]])
    observations = json.loads((prior / "observation.json").read_bytes())["search"]
    start, end = (np.asarray(observations[k]["centre"], dtype=float) for k in ("start", "end"))
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (start, end)):
        raise ValueError("Both observed object centres must have three finite metric coordinates")
    initial = to_local @ (start[:2] - center[:2]) / half[:2]
    final = to_local @ (end[:2] - center[:2]) / half[:2]
    if max(abs(initial)) < 1.05 or max(abs(final)) > 1 or np.linalg.norm(end[:2] - start[:2]) < .045:
        return {"state": "original", "reason": "source object did not visibly move into the preserved footprint"}
    thickness = _open_box(body, geoms[0], half)
    scene.write(staged / "scene.xml", encoding="utf-8", xml_declaration=True)
    checks = _check(staged / "scene.xml", half, thickness)
    state = "revised" if checks["passed"] else "original"
    return {"state": state, "reason": "verified open interior" if checks["passed"] else "physical check failed",
            "destination": destination, "external_dimensions_m": (2 * half).tolist(),
            "wall_thickness_prior_m": thickness, "initial_relative_xy": initial.tolist(),
            "final_relative_xy": final.tolist(), "physical": checks}


def reconstruct(inputs: Path, prior: Path, output: Path) -> dict:
    """Write an intact scenario or an exterior-preserving open receiver verified under gravity."""
    inputs, prior, output = (Path(p).resolve() for p in (inputs, prior, output))
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(inputs) or output.is_relative_to(prior):
        raise ValueError("output must be outside the source inputs and prior reconstruction")
    output.parent.mkdir(parents=True, exist_ok=True)
    baseline = prior / "submission"
    with TemporaryDirectory(dir=output.parent, prefix=".demo-container-") as work:
        staged = Path(work) / "submission"
        shutil.copytree(baseline, staged)
        result = _revise((inputs / "instruction.txt").read_text(encoding="utf-8"), prior, staged)
        if result["state"] == "original":
            shutil.copyfile(baseline / "scene.xml", staged / "scene.xml")
        staged.rename(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "prior", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(reconstruct(args.inputs, args.prior, args.output), allow_nan=False))
