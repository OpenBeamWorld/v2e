# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Fit a free pen, marker or glue stick to two independently sampled calibrated exterior videos.

Install the demo-workspace extra, then run

    python -m openbeam_v2e.reconstruct.demo_rods INPUT BASELINE OUTPUT

INPUT contains cameras.json, timestamps.json and the two synchronized exterior videos. BASELINE
is an observation-authored MuJoCo package with a free capsule named moved on a box named support.
The new directory receives the verified package. Standard output records the source measurements,
independent fitting errors and passive stability decision. An unresolved fit copies the baseline.
"""

import argparse
import json
import math
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np

from ._demo_rod_regions import fit
from .geom import Camera, Intrinsics

ROUND_TOOL = re.compile(r"\b(?:marker|pen|glue stick)\b", re.IGNORECASE)
VIEWS = ("ext1", "ext2")


def read(path):
    return json.loads(path.read_bytes())


def capture(inputs, timestamps, camera, view, times):
    import cv2

    indices = [int(np.abs(timestamps - moment).argmin()) for moment in times]
    frames = []
    stream = cv2.VideoCapture(str(inputs / (view + ".mp4")))
    try:
        for index in indices:
            stream.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = stream.read()
            if not ok:
                raise ValueError(f"missing exterior frame {view}:{index}")
            frames.append(cv2.resize(frame, (camera.width, camera.height), interpolation=cv2.INTER_AREA))
    finally:
        stream.release()
    return {
        "name": view,
        "cam": camera,
        "frames": frames,
        "indices": indices,
        "seconds": timestamps[indices].tolist(),
    }


def sample_views(inputs):
    calibration = read(inputs / "cameras.json")
    timestamps = {
        name: np.asarray(readings, dtype=float)
        for name, readings in read(inputs / "timestamps.json").items()
        if name in VIEWS
    }
    if set(timestamps) != set(VIEWS) or any(
        t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) < 0)
        for t in timestamps.values()
    ):
        raise ValueError("two monotonic calibrated exterior timelines are required")
    begin = max(times[0] for times in timestamps.values())
    end = min(times[-1] for times in timestamps.values())
    if end <= begin:
        raise ValueError("exterior recordings have no common time interval")
    fit_times = np.linspace(begin, end, 14)
    validation_times = begin + (end - begin) * (np.arange(13) + 0.5) / 13
    train, validation = [], []
    for name in VIEWS:
        c = calibration[name]
        pose = np.asarray(c["pose_camera_to_base"], dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"invalid camera pose for {name}")
        intrinsics = Intrinsics(c["width"], c["height"], c["fx"], c["cx"], c["cy"], aspect=c["fy"] / c["fx"])
        cam = Camera(intrinsics, pose[:3, :3].T, pose[:3, 3]).scaled(512 / intrinsics.width)
        a = capture(inputs, timestamps[name], cam, name, fit_times)
        b = capture(inputs, timestamps[name], cam, name, validation_times)
        if len(set(b["indices"])) != len(b["indices"]) or set(a["indices"]) & set(b["indices"]):
            return None
        train.append(a)
        validation.append(b)
    return train, validation


def lab_frame(im):
    import cv2

    return cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype("float32")


def med_frame(seq):
    return np.median(np.stack(seq), axis=0).astype("uint8")


def cue_maps(views):
    import cv2

    for v in views:
        initial = med_frame(v["frames"][:2])
        final = med_frame(v["frames"][-2:])
        i = lab_frame(initial)
        j = lab_frame(final)

        # Local contrast and multi-frame change are image observations.
        def contrast(a):
            back = cv2.GaussianBlur(a, (0, 0), 5.5)
            return np.linalg.norm(a - back, axis=2)

        history = np.stack([np.linalg.norm(lab_frame(frame) - i, axis=2) for frame in v["frames"][2:]])
        finaldelta = np.linalg.norm(i - j, axis=2)
        persistent = np.sqrt(
            np.maximum(0, finaldelta - 6) * np.maximum(0, np.quantile(history, 0.70, axis=0) - 5)
        )
        v.update(
            initial=initial,
            final=final,
            lab_start=i,
            lab_end=j,
            change=np.clip(persistent / 44, 0, 1).astype("float32"),
            sal_start=np.clip(contrast(i) / 42, 0, 1).astype("float32"),
            sal_end=np.clip(contrast(j) / 42, 0, 1).astype("float32"),
        )


def phrase(base):
    return next(x["label"] for x in read(base / "objects.json")["objects"] if x["id"] == "moved")


def angles(a, b):
    return math.degrees(math.acos(np.clip(abs(np.dot(a, b)), -1, 1)))


def source_fit(views, label, z):
    cue_maps(views)
    obj, rec = fit(views, "initial", label, z)
    result = {
        "decision": rec["decision"],
        "frame_indices": {v["name"]: v["indices"] for v in views},
        "candidates": rec["candidates_per_view"],
        "stereo_pairs": rec["stereo_pairs"],
        "finite_rods": rec["finite_rods"],
        "model": obj,
    }
    if obj is None:
        return result
    first = rec["ranked"][0]
    line = first["geometry"]
    center = np.array(obj["centre"])
    axis = np.array(obj["axis_xyz"])
    radii = []
    quality = []
    for idx, v in enumerate(views):
        key = np.array(line["pixels"][idx])
        observed = min(
            rec["image_proposals"][idx], key=lambda x: np.linalg.norm(np.array(x["centre_px"]) - key)
        )
        cam = v["cam"]
        direction = np.cross(axis, center - cam.centre)
        norm = np.linalg.norm(direction)
        if norm <= 1e-8:
            result["decision"] = "end-on observation"
            return result
        normal = direction / norm
        half = obj["radius_m"] * normal
        pixels, depth = cam.project(np.array([center - half, center + half]))
        if min(depth) <= 0:
            result["decision"] = "behind camera"
            return result
        predicted = np.linalg.norm(pixels[1] - pixels[0]) / 2
        scale = observed["half_width_px"] / max(predicted, 1e-8)
        radii.append(float(scale * obj["radius_m"]))
        quality.append(
            {
                "observed_half_width_px": observed["half_width_px"],
                "projected_half_width_px": float(predicted),
                "width_ratio": float(scale),
            }
        )
    result.update(
        view_radius_m=radii,
        width_reprojection=quality,
        stereo_ray_gap_m=line["ray_gap_m"],
        ranked_score=first["score"],
    )
    return result


def _fit(folder, base, out):
    label = phrase(base)
    result = {
        "object": label,
        "source": "two public calibrated exterior views and original observation-only submission",
    }
    if not ROUND_TOOL.search(label):
        return dict(result, state="outside_round_tool_family")
    xml = ET.parse(base / "scene.xml")
    world = xml.find("worldbody")
    if world is None:
        return dict(result, state="unsupported_geometry")
    moved = world.find("body[@name='moved']")
    supports = [b for b in world.findall("body") if b.find("geom[@name='support']") is not None]
    if moved is None or len(supports) != 1 or moved.find("freejoint") is None:
        return dict(result, state="unsupported_geometry")
    table = supports[0]
    geom = table.find("geom[@name='support']")
    geoms = moved.findall("geom")
    # A world-space capsule cannot be substituted into a transformed local support frame.
    supported_frame = not any(
        key in moved.attrib or key in table.attrib for key in ("quat", "axisangle", "xyaxes", "zaxis")
    ) and not any(float(n) != 0 for n in table.get("euler", "0 0 0").split())
    if (
        not supported_frame
        or len(geoms) != 1
        or geoms[0].get("type") != "capsule"
        or geom.get("type") != "box"
        or any(
            key in geom.attrib for key in ("quat", "axisangle", "xyaxes", "zaxis", "euler", "pos", "fromto")
        )
    ):
        return dict(result, state="unsupported_geometry")
    centre = np.fromstring(table.get("pos", "0 0 0"), sep=" ")
    half = np.fromstring(geom.get("size", ""), sep=" ")
    if centre.shape != (3,) or half.shape != (3,) or not np.isfinite([centre, half]).all() or min(half) <= 0:
        return dict(result, state="unsupported_geometry")
    z = float(centre[2] + half[2])
    import cv2

    cv2.setNumThreads(1)
    views = sample_views(folder)
    if views is None:
        return dict(result, state="insufficient_disjoint_frames")
    training, alternate = views
    primary = source_fit(training, label, z)
    result["primary"] = primary
    if primary["decision"] != "supported":
        return dict(result, state="no_unambiguous_primary_surface")
    validation = source_fit(alternate, label, z)
    result["validation"] = validation
    if validation["decision"] != "supported":
        return dict(result, state="no_independent_surface")
    a, b = primary["model"], validation["model"]
    err = {
        "centre_m": float(np.linalg.norm(np.array(a["centre"]) - b["centre"])),
        "axis_deg": angles(a["axis_xyz"], b["axis_xyz"]),
        "length_m": abs(a["length_m"] - b["length_m"]),
        "radius_m": abs(a["radius_m"] - b["radius_m"]),
    }
    result["independent_errors"] = err
    if (
        err["centre_m"] > 0.016
        or err["axis_deg"] > 9
        or err["length_m"] > min(0.024, 0.25 * a["length_m"])
        or err["radius_m"] > min(0.0035, 0.30 * a["radius_m"])
    ):
        return dict(result, state="independent_shape_disagreement")
    widths = [x["width_ratio"] for r in (primary, validation) for x in r["width_reprojection"]]
    if min(widths) < 0.60 or max(widths) > 1.50:
        return dict(result, state="independent_width_disagreement")
    midpoint = (np.asarray(a["centre"]) + b["centre"]) / 2
    axis = np.asarray(a["axis_xyz"]) + np.sign(np.dot(a["axis_xyz"], b["axis_xyz"])) * np.asarray(
        b["axis_xyz"]
    )
    axis /= np.linalg.norm(axis)
    radius = (a["radius_m"] + b["radius_m"]) / 2
    length = (a["length_m"] + b["length_m"]) / 2
    half = (length / 2 - radius) * axis
    bottom = float(midpoint[2] - abs(half[2]) - radius)
    if bottom < z - 0.002:
        return dict(result, state="observed_surface_below_support", observed_bottom=bottom)
    midpoint[2] = max(midpoint[2], z + abs(half[2]) + radius)
    fmt = lambda a: " ".join(f"{x:.8g}" for x in a)
    moved.set("pos", fmt(midpoint))
    moved.set("euler", "0 0 0")
    geoms[0].set("size", fmt([radius]))
    geoms[0].set("fromto", fmt(np.r_[-half, half]))
    trial = out / "passive-check"
    shutil.copytree(base, trial)
    try:
        ET.indent(xml)
        xml.write(trial / "scene.xml", encoding="utf-8", xml_declaration=True)
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(trial / "scene.xml"))
        data = mujoco.MjData(model)
        bid = model.body("moved").id
        mujoco.mj_forward(model, data)
        penetration = max(
            (max(0.0, -float(c.dist)) for c in data.contact if bid in model.geom_bodyid[[c.geom1, c.geom2]]),
            default=0.0,
        )
        drift = drop = 0.0
        for _ in range(math.ceil(0.60 / model.opt.timestep)):
            mujoco.mj_step(model, data)
            drift = max(drift, float(np.linalg.norm(data.xpos[bid, :2] - midpoint[:2])))
            drop = max(drop, abs(float(data.xpos[bid, 2] - midpoint[2])))
        stable = bool(np.isfinite(data.qpos).all() and not np.any(data.warning.number))
        result.update(
            passive={
                "initial_penetration_m": penetration,
                "max_drift_xy_m": drift,
                "max_drift_z_m": drop,
                "finite": stable,
            }
        )
        if not stable or penetration > 0.002 or drift > 0.012 or drop > 0.015:
            return dict(result, state="passive_support_unresolved")
        # Change only the observed tool contact geometry. Preserve the rest of the immutable original package.
        trial.rename(out / "submission")
        return dict(
            result,
            state="revised",
            applied={
                "centre": midpoint.tolist(),
                "axis": axis.tolist(),
                "total_length_m": length,
                "radius_m": radius,
            },
        )
    finally:
        if trial.exists():
            shutil.rmtree(trial)


def reconstruct(inputs: Path, baseline: Path, output: Path) -> dict:
    """Atomically write the observed contact shape or the untouched baseline on abstention."""
    inputs, baseline, output = (Path(p).resolve() for p in (inputs, baseline, output))
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(inputs) or output.is_relative_to(baseline):
        raise ValueError("output must be outside the inputs and baseline")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".demo-rods-") as temp:
        scratch = Path(temp)
        row = _fit(inputs, baseline, scratch)
        final = scratch / "submission"
        if row["state"] != "revised":
            shutil.copytree(baseline, final)
        final.rename(output)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "baseline", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(reconstruct(args.inputs, args.baseline, args.output), allow_nan=False))
