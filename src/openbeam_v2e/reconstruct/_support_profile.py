# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Measure the height difference between two surfaces supporting a horizontal rod."""

import xml.etree.ElementTree as ET

import numpy as np

from . import _leaning_tool as lean


def _edge_samples(gradient, probes):
    """Snap each guide to a sub-pixel peak of local RGB contrast."""
    samples = []
    for along, across in probes:
        column = int(np.rint(along))
        if not 0 < column < gradient.shape[1] - 1:
            continue
        values = gradient[:, column - 1 : column + 2].mean(axis=1)
        lo, hi = max(1, int(across - 3)), min(len(values) - 1, int(across + 4))
        peaks = [i for i in range(lo, hi) if values[i] >= 6 and values[i - 1] < values[i] >= values[i + 1]]
        if peaks:
            i = min(peaks, key=lambda j: abs(j - across) + 4 / values[j])
            left, center, right = values[i - 1 : i + 2]
            offset = 0.5 * (right - left) / (2 * center - right - left)
            samples.append([column, i + offset])
    return np.asarray(samples)


def _edges(image, guides):
    import cv2

    blurred = cv2.GaussianBlur(image.astype(float), (5, 5), 0.77)
    side = np.linalg.norm(cv2.Sobel(blurred, -1, 0, 1, ksize=3), axis=-1) / 8
    end = np.linalg.norm(cv2.Sobel(blurred, -1, 1, 0, ksize=3), axis=-1).T / 8
    result = {}
    for key, points in guides.items():
        if key in ("upper", "lower"):
            count = int(abs(points[1, 0] - points[0, 0]) / 2)
            hits = _edge_samples(side, np.linspace(*points, count))
            if len(hits) >= 4:
                result[key] = hits
        else:
            x, y = points[0]
            hits = _edge_samples(end, [(y + i, x) for i in range(-2, 3)])
            if len(hits):
                result[key] = np.median(hits, axis=0, keepdims=True)
    return result


def _guides(marks, size, transform):
    result = {}
    for key, count in (("upper", 2), ("lower", 2), ("tip", 1), ("heel", 1)):
        value = marks.get(key)
        if value is None:
            continue
        points = lean._points([value] if count == 1 else value, 2, key)
        if len(points) != count or np.any(points < 0) or np.any(points >= size):
            raise ValueError(f"{key} needs {count} point(s) inside the image")
        result[key] = np.round(points @ transform[:2, :2].T + transform[:2, 2], 6)
    return result


def _observe(inputs, prompt, poses):
    import cv2

    results = []
    fractions = (0.02, 0.975, 0.115, 0.993)
    for camera, p, eye, size, indices, frames in lean._video_frames(inputs, fractions, require_distinct=False):
        if len(set(indices)) < 4:
            return []
        for t, key in enumerate(("initial", "deposited")):
            tip, heel = lean._project(poses[t][[0, 2]], p)
            length = np.linalg.norm(heel - tip)
            if not 12 <= length <= np.linalg.norm(size):
                return []
            # Align tip to heel with increasing x. The same rigid image transform
            # rectifies both frame times and the perspective projection.
            dx, dy = (heel - tip) / length
            tr = np.eye(3)
            tr[:2, :2] = [[dx, dy], [-dy, dx]]
            # Leave room on each end for cap foreshortening and transverse
            # bias. Keep a fixed sampling phase between observations.
            padding = np.array([23, 28])
            tr[:2, 2] = padding - tr[:2, :2] @ tip
            guides = _guides(prompt[camera][key], size, tr)
            shape = (int(np.ceil(length)) + 2 * padding[0] + 1, 2 * padding[1] + 1)
            edges = [_edges(cv2.warpAffine(frames[i], tr[:2], shape), guides) for i in (t, t + 2)]
            for observed in edges:
                if not observed.keys() & {"upper", "lower"} or not observed.keys() & {"tip", "heel"}:
                    return []
            results.append(
                {
                    "camera": camera,
                    "eye": eye,
                    "projection": tr @ p,
                    "rotation": tr[:2, :2],
                    "stage": t,
                    "edges": edges,
                    "frames": [indices[t], indices[t + 2]],
                }
            )
    return results


def _outline(p, eye, center, yaw, length, radius, rounded):
    """Project tangents to the shaft and both axial silhouette extrema."""
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    direction = eye - center
    perpendicular = direction - axis * np.dot(direction, axis)
    distance = np.linalg.norm(perpendicular)
    if distance <= radius:
        raise ValueError("Camera is aligned with the shaft")
    normal = perpendicular / distance
    tangent = np.cross(normal, axis)
    ratio = radius / distance
    offsets = ratio * normal + np.array([[-1], [1]]) * np.sqrt(1 - ratio**2) * tangent
    ends = center + np.array([[-0.5], [0.5]]) * axis * length
    sides = ends[None, :, :] + radius * offsets[:, None, :]
    lines = lean._project(sides.reshape(-1, 3), p).reshape(2, 2, 2)
    lines = lines[lines[:, :, 1].mean(axis=1).argsort()]
    delta = lines[:, 1] - lines[:, 0]
    if np.any(delta[:, 0] < 1):
        raise ValueError("Unresolved end-on silhouette")
    slopes = delta[:, 1] / delta[:, 0]
    intercepts = lines[:, 0, 1] - slopes * lines[:, 0, 0]
    angle = 2 * np.pi / 100 * np.arange(100)[:, None]
    caps = ends[:, None, :] + radius * (normal * np.cos(angle) + tangent * np.sin(angle))
    axial = lean._project(caps.reshape(-1, 3), p)[:, 0]
    left = axial.min()
    if rounded:
        # A plane of constant image x is tangent to the tip sphere when its
        # distance from the sphere's center equals the radius.
        x, _, z = p @ np.r_[ends[0] + axis * radius, 1]
        f, _, depth = p[:, :3]
        left = min(
            np.roots(
                [
                    z * z - radius**2 * np.dot(depth, depth),
                    -2 * (x * z - radius**2 * np.dot(f, depth)),
                    x * x - radius**2 * np.dot(f, f),
                ]
            )
        )
    return slopes, intercepts, left, axial.max()


def _errors(params, view, frame, rounded):
    start = 2 + view["stage"] * 4
    center, yaw = params[start : start + 3], params[start + 3]
    slopes, intercepts, left, right = _outline(
        view["projection"], view["eye"], center, yaw, *params[:2], rounded
    )
    if len(params) > 10:
        # One shared calibration offset per camera at both poses.
        bias = params[10:12] if view["camera"] == "ext1" else params[12:14]
        dx, dy = view["rotation"] @ bias
        intercepts += dy - dx * slopes
        left, right = left + dx, right + dx
    lines = {
        "upper": (slopes[0], intercepts[0]),
        "lower": (slopes[1], intercepts[1]),
        "tip": (0, left),
        "heel": (0, right),
    }
    for key, samples in view["edges"][frame].items():
        slope, offset = lines[key]
        yield slope * samples[:, 0] + offset - samples[:, 1]


def _fit(seed, views, rounded, frame, shift, gap=None):
    from scipy.optimize import least_squares

    # Length, radius, then center xyz and yaw for each supported pose.
    span = np.array([0.025, min(0.004, seed[1] * 0.9), 0.03, 0.03, 0.03, 0.37, 0.03, 0.03, 0.03, 0.37])
    if shift:
        seed, span = np.r_[seed, np.zeros(4)], np.r_[span, np.full(4, 4.0)]
    if gap is not None:
        seed, span = np.delete(seed, 8), np.delete(span, 8)

    def expand(x):
        return x if gap is None else np.insert(x, 8, x[4] - gap)

    def residual(x):
        x = expand(x)
        values = []
        for view in views:
            for err in _errors(x, view, frame, rounded):
                values.extend(err * np.sqrt(min(3, len(err)) / len(err)))
        return np.r_[values, 0.75 * x[10:]]

    fit = least_squares(residual, seed, bounds=(seed - span, seed + span), loss="soft_l1")
    if not fit.success:
        raise ValueError("Silhouette fit did not converge")
    x = expand(fit.x)
    held = [np.mean([np.mean(abs(e)) for e in _errors(x, view, 1 - frame, rounded)]) for view in views]
    return float(x[4] - x[8]), np.asarray(held).reshape(2, 2)


def measure(inputs, prompt, poses, seed):
    """Compare relative support heights with both time splits and camera offset budgets."""
    rounded = prompt.get("rounded_tip", False)
    if not isinstance(rounded, bool):
        raise TypeError("rounded_tip must be a boolean")
    views = _observe(inputs, prompt, poses)
    if len(views) != 4:
        return {"accepted": False, "reason": "unresolved silhouette"}
    previous = float(seed[4] - seed[8])
    trials = []
    for shift in (False, True):
        for frame in (0, 1):
            try:
                gap, revised = _fit(seed, views, rounded, frame, shift)
                _, control = _fit(seed, views, rounded, frame, shift, previous)
            except (ValueError, np.linalg.LinAlgError) as err:
                return {"accepted": False, "reason": str(err)}
            gain = (control - revised).mean(axis=1)
            improves = np.all(gain > 0) and revised.max() < 3 if shift else gain.mean() > 0
            trials.append(
                {
                    "offset_limit_px": 4 if shift else 0,
                    "frame": frame,
                    "gap_m": gap,
                    "held_gain_by_camera_px": gain.tolist(),
                    "improves": bool(improves),
                    "held_error_px": revised.tolist(),
                    "control_error_px": control.tolist(),
                }
            )
    fixed, fixed_check, gap, check = [trial["gap_m"] for trial in trials]
    repeat = abs(gap - check)
    sensitivity = max(repeat, abs(gap - fixed), abs(check - fixed_check))
    accepted = all(t["improves"] for t in trials) and sensitivity < 0.006 and abs(gap - previous) > repeat
    return {
        "accepted": accepted,
        "gap_m": gap,
        "previous_gap_m": previous,
        "repeat_m": repeat,
        "sensitivity_m": sensitivity,
        "trials": trials,
        "frame_pairs": [v["frames"] for v in views],
    }


def refine_support(inputs, prompt, poses, seed, scene, result):
    """Anchor the transfer to the calibrated stationary bowl and test the resulting foot."""
    from .demo_tool_priors import _values

    measurement = measure(inputs, prompt, poses, seed)
    result["support_profile"] = measurement
    if not measurement["accepted"]:
        return
    previous = scene.read_bytes()
    tree = ET.ElementTree(ET.fromstring(previous))
    holder = tree.find("worldbody/body[@name='source']")
    table = tree.find("worldbody/body[@name='target']")
    stand = holder.find("geom[@name='source_foot']")
    base = holder.find("geom[@name='source_base']")
    bottom = _values(base, "pos", 3)[2]
    half = _values(base, "size", 2)[1]
    height = measurement["gap_m"] - 2 * half
    if stand is None or not 1e-5 < height <= 0.030:
        measurement.update(accepted=False, reason="incompatible bowl foot")
        return
    # The foot's top is flush with the underside of the interior floor.
    # The table and bottom of the foot move together.
    plane = _values(holder, "pos", 3)[2] + bottom + half - measurement["gap_m"]
    table_pos = _values(table, "pos", 3)
    table_pos[2] = plane - _values(table.find("geom[@name='support']"), "size", 3)[2]
    table.set("pos", " ".join(f"{v:.10g}" for v in table_pos))
    stand.set("pos", f"0 0 {bottom - half - height / 2:.10g}")
    stand.set("size", f"{_values(stand, 'size', 2)[0]:.10g} {height / 2:.10g}")
    tree.write(scene, encoding="utf-8", xml_declaration=True)
    rest = lean._rest(scene)
    opening = lean.check_round_shell(scene, body_name="source", exclude_body="moved", **result["holder"])
    difference = np.subtract(rest["endpoints_m"], result["passive"]["endpoints_m"])
    measurement["rest_change_m"] = float(np.linalg.norm(difference, axis=1).max())
    if not rest["passed"] or not opening["passed"] or measurement["rest_change_m"] >= 0.001:
        scene.write_bytes(previous)
        measurement.update(accepted=False, reason="inconsistent support under gravity")
        return
    result.update(passive=rest, aperture=opening, tabletop_m=plane, foot_height_m=height)
