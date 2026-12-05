# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Fit a supported round vessel from the calibrated views in which its opening is visible."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ._vessel_contours import contour_features

# Nominal rim radius, height (metres), and ratio of base to rim radius.
_DIMENSIONS = {
    "cup": (0.043, 0.092, 0.76),
    "mug": (0.044, 0.091, 0.94),
    "pot": (0.090, 0.086, 0.86),
    "bowl": (0.081, 0.055, 0.58),
}
_CAMERAS = ("ext1", "ext2")


def _video_frames(folder, fractions, *, max_width=None, require_distinct=True):
    import cv2

    calibration = json.loads((folder / "cameras.json").read_bytes())
    times = json.loads((folder / "timestamps.json").read_bytes())
    stamps = {name: np.asarray(times[name], dtype=float) for name in _CAMERAS}
    if any(
        t.ndim != 1 or len(t) < 4 or not np.isfinite(t).all() or np.any(np.diff(t) < 0)
        for t in stamps.values()
    ):
        raise ValueError("Both exterior streams require four ordered finite timestamps")
    begin = max(t[0] for t in stamps.values())
    end = min(t[-1] for t in stamps.values())
    if end <= begin:
        raise ValueError("The exterior streams have no common time interval")
    for name in _CAMERAS:
        camera = calibration[name]
        pose = np.asarray(camera["pose_camera_to_base"], dtype=float)
        width, height = camera["width"], camera["height"]
        fx, fy, cx, cy = (camera[key] for key in ("fx", "fy", "cx", "cy"))
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1.0, atol=1e-4)
            or not np.isfinite([width, height, fx, fy, cx, cy]).all()
            or min(width, height, fx, fy) <= 0
        ):
            raise ValueError(f"Invalid exterior camera calibration for {name}")
        scale = min(1.0, max_width / width) if max_width is not None else 1.0
        size = (round(scale * width), round(scale * height))
        intrinsic = np.array(
            [[scale * fx, 0, scale * cx], [0, scale * fy, scale * cy], [0, 0, 1.0]]
        )
        projection = intrinsic @ np.linalg.inv(pose)[:3]
        indices = [
            int(np.argmin(abs(stamps[name] - (begin + t * (end - begin)))))
            for t in fractions
        ]
        if require_distinct and len(set(indices)) != len(indices):
            raise ValueError(f"{name} cannot provide four independent source frames")
        capture = cv2.VideoCapture(str(folder / (name + ".mp4")))
        frames = []
        try:
            for idx in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = capture.read()
                if not ok or frame.shape[:2] != (height, width):
                    raise ValueError(
                        f"{name} frame {idx} is missing or disagrees with its calibration"
                    )
                frames.append(
                    cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                    if scale != 1.0
                    else frame
                )
        finally:
            capture.release()
        yield name, projection, pose[:3, 3], size, indices, frames


def _frames(folder, role):
    import cv2

    phases = (2, 3, 0) if role == "source" else (0, 1, 3)
    views = []
    for name, projection, origin, size, indices, raw in _video_frames(
        folder, (0.035, 0.115, 0.845, 0.955), max_width=800
    ):
        frames = [cv2.GaussianBlur(frame, (3, 3), 0.65) for frame in raw]
        first, held, _ = phases
        delta = np.max(
            abs(frames[first].astype(float) - frames[held].astype(float)), axis=2
        )
        stable = cv2.GaussianBlur(np.uint8(delta < 32), (3, 3), 0.65)
        evidence = []
        for idx in phases:
            image = frames[idx]
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            evidence.append(
                dict(
                    image=image,
                    dx=cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
                    dy=cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
                    stable=stable,
                )
            )
        views.append(
            dict(
                projection=projection,
                origin=origin,
                size=size,
                phases=evidence,
                camera=name,
                frame_indices=[indices[i] for i in phases],
            )
        )
    return views


def _candidates(seed, dimensions, support_z, observed_xy, family):
    radius, height, taper = _DIMENSIONS[family]
    length, width, prior_height = dimensions
    coords = [
        seed + [x, y]
        for x in np.arange(-0.06, 0.0601, 0.02)
        for y in np.arange(-0.06, 0.0601, 0.02)
        if x * x + y * y <= 0.068**2
    ]
    if np.linalg.norm(observed_xy - seed) < 0.18:
        coords.extend([observed_xy, (observed_xy + seed) / 2])
    radii = np.unique(
        np.round(
            np.r_[
                radius * np.arange(0.72, 1.30, 0.11),
                np.clip((length + width) / 4, 0.65 * radius, 1.4 * radius),
            ],
            4,
        )
    )
    heights = np.unique(
        np.round(
            np.r_[
                np.arange(max(0.027, 0.48 * height), min(0.20, 1.75 * height), 0.008),
                height,
                np.clip(prior_height, 0.45 * height, 1.85 * height),
            ],
            4,
        )
    )
    tapers = np.unique(np.clip([taper - 0.11, taper, taper + 0.11], 0.43, 0.99))
    return np.array(
        [[*xy, r, h, t, support_z] for xy in coords for r in radii for h in heights for t in tapers]
    )


def _fit(views, candidates, family, label, seed, observed_xy):
    # Tile the rim and side projections to bound peak memory for long, high-resolution recordings.
    blocks = [
        np.stack([contour_features(batch, view, label) for view in views])
        for batch in np.array_split(candidates, math.ceil(len(candidates) / 224))
    ]
    features = np.concatenate(blocks, axis=2)  # camera, time, candidate, feature
    radius, height, taper = _DIMENSIONS[family]
    prior = (
        0.025 * abs(np.log(candidates[:, 2] / radius))
        + 0.035 * abs(np.log(candidates[:, 3] / height))
        + 0.015 * abs(candidates[:, 4] - taper)
        + 0.28 * np.linalg.norm(candidates[:, :2] - seed, axis=1)
    )
    rim, bottom, side, color, stable, visible = np.moveaxis(features, -1, 0)
    image_score = 0.40 * rim + 0.23 * bottom + 0.20 * side + 0.09 * color + 0.08 * stable
    score = 0.57 * image_score.min(0) + 0.43 * image_score.mean(0) - prior
    credible = (
        (visible.min((0, 1)) >= 0.65)
        & (stable[:, :2].min((0, 1)) >= 0.55)
        & (np.linalg.norm(candidates[:, :2] - observed_xy, axis=1) <= candidates[:, 2] + 0.076)
    )
    if not credible.any():
        return None, {"reason": "No visible vessel near the source observation"}
    choices = [int(np.argmax(np.where(credible, score[phase], -10))) for phase in (0, 1)]
    primary, held = candidates[choices]
    chosen = choices[0]
    repeatable = (
        abs(primary[3] - held[3]) <= 0.026
        and abs(primary[2] - held[2]) <= 0.020
        and np.linalg.norm(primary[:2] - held[:2]) <= 0.043
    )
    checks = dict(
        repeated_pose=bool(repeatable),
        visible_rim=bool(rim[:, :2, chosen].min() >= 0.15),
        lower_outline=bool((bottom[:, :2, chosen] + 0.55 * side[:, :2, chosen]).min() >= 0.17),
        opposite_phase=bool(image_score[:, 2, chosen].min() >= 0.22),
        surface_color=bool(color[:, :2, chosen].min() >= 0.27),
    )
    report = dict(
        checks=checks,
        fit=primary.tolist(),
        held=held.tolist(),
        features=features[:, :, chosen].tolist(),
        hypotheses=len(candidates),
    )
    return (primary if all(checks.values()) else None), report


def _vector(values, size, name):
    values = np.asarray(values, dtype=float)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"{name} requires {size} finite values")
    return values


def measure_round_vessel(
    inputs: Path,
    *,
    label: str,
    role: str,
    prior_center_xy_m,
    prior_dimensions_m,
    support_z_m: float,
    observed_object_xy_m,
) -> dict:
    """Measure a cup, mug, pot or bowl relative to its observed support plane.

    For 'source', observed_object_xy_m is the departing object's start in metres. For 'target',
    it is its observed deposit location. The two-view test uses empty-at-end or empty-at-start
    video frames respectively. An unmatched vessel returns evidence and no geometry.
    """
    if role not in ("target", "source"):
        raise ValueError("role must be 'source' or 'target'")
    label = label.casefold()
    found = re.search(r"\b(cup|mug|bowl|pot)\b", label)
    if not found:
        raise ValueError("The label must name a cup, mug, bowl or pot")
    seed = _vector(prior_center_xy_m, 2, "prior_center_xy_m")
    dims = _vector(prior_dimensions_m, 3, "prior_dimensions_m")
    observed = _vector(observed_object_xy_m, 2, "observed_object_xy_m")
    if np.any(dims <= 0) or not np.isfinite(support_z_m):
        raise ValueError("Positive exterior dimensions and a finite support-plane height are required")
    views = _frames(Path(inputs), role)
    if np.linalg.norm(views[0]["origin"] - views[1]["origin"]) < 1e-5:
        raise ValueError("Vessel triangulation needs two distinct camera locations")
    family = found.group(1)
    candidates = _candidates(seed, dims, support_z_m, observed, family)
    fit, evidence = _fit(views, candidates, family, label, seed, observed)
    result = dict(
        role=role,
        family=family,
        accepted=fit is not None,
        evidence=evidence,
        frames={v["camera"]: v["frame_indices"] for v in views},
    )
    if fit is not None:
        x, y, radius, height, taper, z = map(float, fit)
        result["geometry"] = dict(
            center_xy_m=[x, y],
            support_z_m=z,
            base_radius_m=radius * taper,
            rim_radius_m=radius,
            height_m=height,
        )
    return result


def _format(values):
    return " ".join(format(float(value), ".8g") for value in values)


def _wall_thickness(base, rim):
    return min(0.005, max(0.0018, 0.055 * min(base, rim)))


def add_round_shell(
    asset: ET.Element,
    body: ET.Element,
    *,
    center_xy_m,
    support_z_m,
    base_radius_m,
    rim_radius_m,
    height_m,
    material=None,
) -> float:
    """Install a 20-sided open frustum in a fixed MJCF body, returning its prior wall thickness in metres."""
    center = _vector(center_xy_m, 2, "center_xy_m")
    base, rim, height, support = _vector([base_radius_m, rim_radius_m, height_m, support_z_m], 4, "shell")
    thickness = _wall_thickness(base, rim)
    if min(base, rim, height) <= thickness:
        raise ValueError("Exterior dimensions must exceed the engineering wall thickness")
    name = body.get("name")
    if not name or asset.tag != "asset" or body.tag != "body":
        raise ValueError("A named MJCF body and asset element are required")
    if body.get("mocap") == "true" or any(child.tag != "geom" for child in body):
        raise ValueError("The shell needs an independently positioned, fixed geometry body")
    mesh_name = name + "_wall_shape"
    if any(child.get("name") == mesh_name for child in asset.findall("mesh")):
        raise ValueError(f"The MJCF wall mesh {mesh_name!r} already exists")
    material = dict(material or {})
    # Thin 1.8–5 mm walls need a shorter contact time constant at the standard 2 ms timestep.
    material.setdefault("solref", ".006 1")
    material.setdefault("priority", "1")
    if material.keys() - {"material", "rgba", "density", "friction", "solref", "solimp", "priority", "group"}:
        raise ValueError("Only material and contact properties can be supplied for shell geoms")
    if not all(isinstance(value, str) for value in material.values()):
        raise ValueError("MJCF material properties must be strings")
    walls = 20
    vertices = []
    for radius, level in ((base, -height / 2), (rim, height / 2)):
        for side in (radius - thickness, radius):
            for angle in (-np.pi / walls, np.pi / walls):
                vertices.extend([side * np.cos(angle), side * np.sin(angle), level])
    ET.SubElement(asset, "mesh", name=mesh_name, vertex=_format(vertices))
    for geom in body.findall("geom"):
        body.remove(geom)
    body.set("pos", _format([*center, support + height / 2]))
    for key in ("quat", "euler", "axisangle", "xyaxes", "zaxis"):
        body.attrib.pop(key, None)
    ET.SubElement(
        body,
        "geom",
        name=name + "_base",
        type="cylinder",
        size=_format([base, thickness / 2]),
        pos=_format([0, 0, (-height + thickness) / 2]),
        **material,
    )
    for i in range(walls):
        half_angle = np.pi * i / walls
        ET.SubElement(
            body,
            "geom",
            name=f"{name}_wall_{i}",
            type="mesh",
            mesh=mesh_name,
            quat=_format([np.cos(half_angle), 0, 0, np.sin(half_angle)]),
            **material,
        )
    return thickness


def check_round_shell(
    scene: Path,
    *,
    body_name: str,
    center_xy_m,
    support_z_m,
    base_radius_m,
    rim_radius_m,
    height_m,
    exclude_body: str | None = None,
) -> dict:
    """Cast six vertical floor rays and eight outward wall rays through the compiled collision geometry."""
    import mujoco

    center = _vector(center_xy_m, 2, "center_xy_m")
    base, rim, height, z = _vector([base_radius_m, rim_radius_m, height_m, support_z_m], 4, "shell")
    thickness = _wall_thickness(base, rim)
    if min(base, rim, height) <= thickness:
        raise ValueError("Exterior dimensions must exceed the engineering wall thickness")
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    skip = model.body(exclude_body).id if exclude_body else -1
    body = model.body(body_name).id
    samples = []

    def trace(group, start, direction, expected_name, interval):
        gid = np.array([-1], dtype=np.int32)
        depth = mujoco.mj_ray(model, data, start, direction, None, 1, skip, gid)
        name = model.geom(gid[0]).name if gid[0] >= 0 else None
        passed = (
            gid[0] >= 0
            and model.geom_bodyid[gid[0]] == body
            and name is not None
            and name.startswith(expected_name)
            and interval[0] <= depth <= interval[1]
        )
        samples.append(dict(surface=group, hit=name, distance_m=float(depth), passed=bool(passed)))

    origin_z = z + height + 0.012
    expected_floor = origin_z - (z + thickness)
    for angle in np.arange(6) * np.pi / 3:
        start = np.r_[center + 0.4 * base * np.array([np.cos(angle), np.sin(angle)]), origin_z]
        trace(
            "floor",
            start,
            np.array([0.0, 0.0, -1.0]),
            body_name + "_base",
            (expected_floor - 0.001, expected_floor + 0.001),
        )
    wall_depth = min(0.005, (height - thickness) / 2)
    section_radius = rim + (base - rim) * wall_depth / height
    # The inner surface has a polygonal inradius between two adjacent wedge vertices.
    min_ray = (section_radius - thickness) * np.cos(np.pi / 20) - 0.001
    max_ray = section_radius - thickness + 0.001
    # Aim at wall interiors. A zero-width ray exactly along a convex-mesh joint is numerically ambiguous.
    for angle in np.arange(8) * np.pi / 4 + np.pi / 40:
        direction = np.r_[np.cos(angle), np.sin(angle), 0.0]
        trace(
            "wall",
            np.r_[center, z + height - wall_depth],
            direction,
            body_name + "_wall_",
            (min_ray, max_ray),
        )
    return {"passed": all(sample["passed"] for sample in samples), "rays": samples}
