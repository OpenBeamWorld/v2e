# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Fit coaxial cap and barrel geometry on a stationary, horizontal tabletop."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from xml.etree import ElementTree as ET

import numpy as np

from .cuboid_comparison import _agreement, _hull, _points
from .round_vessel import _video_frames
from .stereo_cylinder import _pixels

_AZIMUTH = np.linspace(0, 2 * np.pi, 80, endpoint=False)
_ANGLES = _AZIMUTH[:32] * 80 / 32
_DIRECTIONS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


def _contour(image, polygon, margin):
    import cv2

    points = _points(polygon, 2, "section outline")
    if np.any(points < 0) or np.any(points >= image.shape[1::-1]):
        raise ValueError("Section outlines must fall within the crop")
    _hull(points)
    inside = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(inside, np.rint(points).astype(np.int32), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
    inner, outer = cv2.erode(inside, kernel), cv2.dilate(inside, kernel)
    if np.count_nonzero(inner) < 5 or np.count_nonzero(outer == 0) < 5:
        raise ValueError("Each outline needs visible interior pixels and a background margin")
    mask = np.where(outer, cv2.GC_PR_BGD, cv2.GC_BGD).astype(np.uint8)
    mask[inside == 1] = cv2.GC_PR_FGD
    mask[inner == 1] = cv2.GC_FGD
    cv2.setRNGSeed(5)
    cv2.grabCut(image, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    rows, columns = np.where(mask & 1)
    hull = _hull(np.column_stack((columns, rows)))
    sample = np.zeros_like(inside)
    cv2.fillConvexPoly(sample, hull.astype(np.int32), 1)
    sample = cv2.erode(sample, np.ones((3, 3), np.uint8))
    if not sample.any():
        raise ValueError("Section has no interior color samples")
    return hull, np.median(image[sample != 0], axis=0)[::-1] / 255.0


def _observe(inputs, prompt):
    views, colors = [], []
    for name, projection, origin, size, indices, frames in _video_frames(inputs, (0.025, 0.095)):
        view = prompt[name]
        crop = np.asarray(view["crop_xywh"])
        if crop.shape != (4,) or not np.issubdtype(crop.dtype, np.integer):
            raise ValueError("crop_xywh requires four integer pixel coordinates")
        left, top, width, height = map(int, crop)
        if not (0 <= left < left + width <= size[0] and 0 <= top < top + height <= size[1]):
            raise ValueError("Crop exceeds the calibrated image")
        outlines = {}
        for frame, margin in product(range(2), (2, 3)):
            image = frames[frame][top : top + height, left : left + width].copy()
            parts = [_contour(image, view[part], margin) for part in ("cap", "barrel")]
            outlines[frame, margin] = [poly + (left, top) for poly, _ in parts]
            if margin == 3:
                colors.append([color for _, color in parts])
        views.append(
            {
                "name": name,
                "projection": projection,
                "origin": origin,
                "frames": indices,
                "outlines": outlines,
            }
        )
    if np.linalg.norm(views[0]["origin"] - views[1]["origin"]) < 0.01:
        raise ValueError("The calibrated cameras need a stereo baseline")
    return views, np.median(colors, axis=0)


def _rings(params, support_z):
    x, y, yaw, pitch, length, fraction, cap, barrel = params[:8]
    axis = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
    tangent = np.array([-np.sin(yaw), np.cos(yaw), 0])
    ring = np.cos(_AZIMUTH)[:, None] * tangent + np.sin(_AZIMUTH)[:, None] * np.cross(axis, tangent)
    offsets = [-length / 2, -length / 2 + length * fraction, length / 2]
    lowest = min(
        s * axis[2] - r * np.cos(pitch) for i, r in enumerate((cap, barrel)) for s in offsets[i : i + 2]
    )
    center = np.array([x, y, support_z - lowest])
    ends = np.array([center + s * axis for s in offsets])
    shapes = [np.vstack((ends[i] + r * ring, ends[i + 1] + r * ring)) for i, r in enumerate((cap, barrel))]
    return shapes, ends


def _project(points, projection):
    pixels = _pixels(points, projection)
    if pixels is None:
        raise ValueError("Tool must be in front of both cameras")
    return pixels


def _fit(views, key, center, axis, support_z, shift_limit):
    from scipy.optimize import least_squares

    # Resolve the rod's ambiguous direction using the observed cap-to-barrel vector.
    direction = _project(np.stack((center, center + 0.08 * axis)), views[0]["projection"])
    cap, barrel = views[0]["outlines"][key]
    yaw = np.arctan2(axis[1], axis[0])
    if np.dot(direction[1] - direction[0], barrel.mean(0) - cap.mean(0)) < 0:
        yaw += np.pi

    def boundary(points):
        return (points @ _DIRECTIONS.T).max(axis=0)

    observed = np.array([[boundary(part) for part in v["outlines"][key]] for v in views])

    def residual(params):
        shapes, _ = _rings(params, support_z)
        predicted = np.array(
            [
                [boundary(_project(part, view["projection"]) + shift) for part in shapes]
                for view, shift in zip(views, params[8:].reshape(2, 2))
            ]
        )
        # Alternate directions are reserved for comparing the actual deployed silhouette.
        edge = (predicted - observed)[:, :, ::2].ravel()
        return np.r_[edge, 0.85 * params[8:], params[3] / 0.035]

    start = np.r_[center[:2], yaw, 0, 0.13, 0.22, 0.0075, 0.0075, np.zeros(4)]
    lower = np.r_[
        center[:2] - 0.045, yaw - 0.65, -0.10, 0.075, 0.10, 0.0035, 0.0035, np.full(4, -shift_limit)
    ]
    upper = np.r_[center[:2] + 0.045, yaw + 0.65, 0.10, 0.180, 0.40, 0.013, 0.013, np.full(4, shift_limit)]
    fit = least_squares(residual, start, bounds=(lower, upper), loss="soft_l1", f_scale=1.2, max_nfev=300)
    return fit


def _supported_sections(params, solutions):
    radii = np.stack(solutions)[:, 6:8]
    lower, upper = radii.min(axis=0), radii.max(axis=0)
    common = bool(max(lower) <= min(upper))
    length, fraction, cap, barrel = params[4:8]
    if common:
        cap = barrel = fraction * cap + (1 - fraction) * barrel
        params[6:8] = cap
    # The larger section rests at the seam, the smaller at the far end.
    span = length * (1 - fraction if cap >= barrel else fraction)
    params[3] = np.arctan2(barrel - cap, span)
    return {"shared_radius": common, "radius_ranges_m": np.column_stack((lower, upper)).tolist()}


def _prior(scene, prompt):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    table, rod = model.geom("support").id, model.geom("moved_body").id
    vertical = data.geom_xmat[table].reshape(3, 3)[:, 2]
    if (
        model.geom_type[table] != mujoco.mjtGeom.mjGEOM_BOX
        or model.body(model.geom_bodyid[table]).name != "table"
        or model.body_weldid[model.geom_bodyid[table]] != 0
        or not np.allclose(vertical, (0, 0, 1), atol=1e-6)
    ):
        raise ValueError("Expected a stationary horizontal table box")
    z = float(data.geom_xpos[table, 2] + model.geom_size[table, 2])
    center = data.geom_xpos[rod].copy()
    rotation = data.geom_xmat[rod].reshape(3, 3)
    radius, half_length = model.geom_size[rod, :2]
    axis = np.asarray(prompt.get("axis", rotation[:, 2]), dtype=float)
    if (
        axis.shape != (3,)
        or not np.isclose(np.linalg.norm(axis), 1)
        or abs(axis[2]) > 0.1
        or abs(axis @ rotation[:, 2]) < 0.999
    ):
        raise ValueError("The observed axis must agree with the prior horizontal capsule")
    # Compare against the actual rounded ends of the old collision shape.
    elevation, azimuth = np.meshgrid(
        np.linspace(-np.pi / 2, np.pi / 2, 23), np.linspace(0, 2 * np.pi, 36, endpoint=False)
    )
    sphere = radius * np.column_stack(
        (
            (np.cos(elevation) * np.cos(azimuth)).ravel(),
            (np.cos(elevation) * np.sin(azimuth)).ravel(),
            np.sin(elevation).ravel(),
        )
    )
    ends = np.vstack([sphere + (0, 0, delta) for delta in (-half_length, half_length)])
    return center, axis, z, ends @ rotation.T + center


def _compare(view, prior, candidate):
    outlines = [_hull(np.vstack(view["outlines"][t, 3])) for t in range(2)]
    repeat, noise = _agreement(*outlines, _DIRECTIONS)

    def check(points):
        pixels = _hull(_project(points, view["projection"]))
        return _agreement(pixels, outlines[1], _DIRECTIONS)

    old_iou, old_error = check(prior)
    new_iou, new_error = check(candidate)
    return {
        "camera": view["name"],
        "frames": view["frames"],
        "parent_iou": old_iou,
        "candidate_iou": new_iou,
        "repeat_iou": repeat,
        "parent_error_px": old_error,
        "candidate_error_px": new_error,
        "repeat_error_px": noise,
        "improves": new_iou - old_iou > max(0.025, 1 - repeat) and old_error - new_error > max(0.28, noise),
    }


def _emit(body, ends, radii, colors):
    def vector(values):
        return " ".join(format(float(value), ".10g") for value in values)

    geom = body.find("geom")
    attributes = geom.attrib.copy()
    for name in (
        "name",
        "type",
        "size",
        "rgba",
        "pos",
        "fromto",
        "quat",
        "euler",
        "axisangle",
        "zaxis",
        "xyaxes",
    ):
        attributes.pop(name, None)
    body.remove(geom)
    center = (ends[0] + ends[2]) / 2
    body.set("pos", vector(center))
    for name in ("quat", "euler", "axisangle", "zaxis", "xyaxes"):
        body.attrib.pop(name, None)
    for index, name in enumerate(("moved_cap", "moved_body")):
        ET.SubElement(
            body,
            "geom",
            {
                "name": name,
                "type": "cylinder",
                "size": vector([radii[index]]),
                "fromto": vector((ends[index : index + 2] - center).ravel()),
                "rgba": vector([*colors[index], 1]),
                **attributes,
            },
        )


def _passive(scene):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body("moved").id
    start = data.xpos[body].copy()
    for _ in range(int(1.15 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    contacts = set()
    for point in data.contact:
        bodies = model.geom_bodyid[point.geom]
        if body in bodies:
            contacts.update(model.body(int(other)).name for other in bodies if other != body)
    finite = bool(
        np.isfinite(data.qpos).all()
        and np.isfinite(data.qvel).all()
        and not any(warning.number for warning in data.warning)
    )
    drift = float(np.linalg.norm(data.xpos[body] - start))
    speed = float(np.linalg.norm(data.cvel[body, 3:]))
    spin = float(np.linalg.norm(data.cvel[body, :3]))
    return {
        "passed": finite and contacts == {"table"} and drift < 0.012 and speed < 0.05 and 0.013 * spin < 0.05,
        "contact_bodies": sorted(contacts),
        "drift_m": drift,
        "speed_mps": speed,
        "spin_rad_s": spin,
        "mass_kg": float(model.body_mass[body]),
        "finite": finite,
    }


def refine_sections(inputs, scene, prompt):
    """Refine the staged free tool. The caller restores the parent XML on abstention."""
    tree = ET.parse(scene)
    body = tree.find("worldbody/body[@name='moved']")
    if (
        body is None
        or body.find("freejoint") is None
        or len(body) != 2
        or body.find("geom[@name='moved_body'][@type='capsule']") is None
    ):
        raise ValueError("Expected a single free moved_body capsule")
    geom = body.find("geom")
    if "mass" in geom.attrib or "density" not in geom.attrib:
        raise ValueError("Specify the measured density instead of duplicating a fixed mass across sections")
    center, axis, z, prior = _prior(scene, prompt)
    heights = [z]
    if "alternate_support_z_m" in prompt:
        alternate = float(prompt["alternate_support_z_m"])
        if not np.isfinite(alternate):
            raise ValueError("Alternate support height must be finite")
        heights.append(alternate)
    # GrabCut has a thread-local random seed. Keep deterministic mask initialization
    # isolated from the caller's other OpenCV operations.
    with ThreadPoolExecutor(max_workers=1) as worker:
        views, colors = worker.submit(_observe, inputs, prompt).result()

    solutions, initial = [], []
    budget_limited = 0
    for frame, margin, shift, height in product(range(2), (2, 3), (1e-7, 4.0), heights):
        fit = _fit(views, (frame, margin), center, axis, height, shift)
        budget_limited += int(fit.status == 0)
        solutions.append(fit.x)
        if frame == 0 and shift == 1e-7 and height == z:
            initial.append(fit.x)
    params = np.median(initial, axis=0)
    widths = _supported_sections(params, solutions)
    shapes, ends = _rings(params, z)
    comparison = [_compare(view, prior, np.vstack(shapes)) for view in views]
    result = {
        "state": "original",
        "reason": "insufficient held silhouette improvement",
        "support_heights_m": heights,
        "fit_count": len(solutions),
        "fits_at_iteration_limit": budget_limited,
        "station_centers_m": ends.tolist(),
        "radii_m": params[6:8].tolist(),
        "rgb": colors.tolist(),
        "comparison": comparison,
        **widths,
    }
    if all(view["improves"] for view in comparison):
        _emit(body, ends, params[6:8], colors)
        tree.write(scene, encoding="utf-8", xml_declaration=True)
        result["passive"] = _passive(scene)
        if result["passive"]["passed"]:
            result.update(state="revised", reason="two-view section fit on stable support")
        else:
            result["reason"] = "passive stability or table contact failed"
    return result
