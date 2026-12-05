# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Estimate the bowl interior supporting a tool from its resting and deposited poses."""

import numpy as np

from . import _leaning_tool as lean


def _views(inputs, prompt):
    views = []
    for camera, projection, origin, size, indices, images in lean._video_frames(inputs, (0.02, 0.09, 0.975)):
        annotation = prompt[camera]
        rim = lean._points(annotation["rim"], 2, "rim")
        width = float(annotation["width_px"])
        if len(rim) < 6 or not 2 <= width < min(size):
            raise ValueError("Supply six or more rim pixels and a resolved shaft width in pixels")
        view = {
            "camera": camera,
            "projection": projection,
            "origin": origin,
            "rim": rim,
            "width": width,
            "frames": indices,
        }
        for label, optional in (("initial", 2), ("deposited", 0)):
            raw = annotation[label]
            if len(raw) != 3 or any(point is None for i, point in enumerate(raw) if i != optional):
                raise ValueError("Supply tip, seam and heel. Only the initial heel or final tip can be missing")
            mask = np.array([point is not None for point in raw])
            marks = np.full((3, 2), np.nan)
            marks[mask] = lean._points([point for point in raw if point is not None], 2, label)
            view[label] = marks
        observed = np.vstack((view["initial"], rim))
        all_marks = np.vstack((observed, view["deposited"]))
        if np.any(all_marks < 0) or np.any(all_marks >= size):
            raise ValueError(f"{camera}: landmarks outside the calibrated frame")
        visible = np.isfinite(observed[:, 0])
        held, retained = lean._held_points(images, observed[visible])
        observed[visible] = held
        visible[visible] = retained
        view["held_tool"] = observed[:3]
        view["visible"] = visible[:3]
        view["held_rim"] = observed[3:][visible[3:]]
        views.append(view)
    if np.linalg.norm(views[0]["origin"] - views[1]["origin"]) < 0.01:
        raise ValueError("The calibrated cameras need a stereo baseline")
    return views


def _stereo(views, label):
    paired = np.isfinite([v[label] for v in views]).all(axis=(0, 2))
    points, _ = lean._paired_points(views, [v[label][paired] for v in views])
    return points


def _rim(views):
    from scipy.optimize import least_squares

    guess = lean._triangulate(views, [(v["rim"].min(0) + v["rim"].max(0)) / 2 for v in views])

    def residual(x):
        return np.concatenate([lean._circle_error(v["rim"], v["projection"], x[:2], x[2], x[3]) for v in views])

    bounds = (np.r_[guess - 0.10, 0.035], np.r_[guess + 0.10, 0.115])
    return least_squares(residual, np.r_[guess, 0.081], bounds=bounds, loss="soft_l1", f_scale=1.5).x


def _stations(x):
    """Share the measured total length and seam fraction across two object poses."""
    yaw, tilt = x[10:12]
    direction = np.array([np.cos(yaw) * np.cos(tilt), np.sin(yaw) * np.cos(tilt), np.sin(tilt)])
    offsets = np.array([0, x[6], 1])[:, None] * x[5]
    initial = x[7:10] + direction * offsets
    deposited = x[12:15] + [np.cos(x[15]), np.sin(x[15]), 0] * offsets
    return initial, deposited


def _fit(views, radius, shift):
    from scipy.optimize import least_squares

    first, last = _stereo(views, "initial"), _stereo(views, "deposited")
    if len(first) < 3 and len(last) < 3:
        raise ValueError("Supply both ends in both cameras at one common time")
    complete = last if len(last) == 3 else first
    length = np.linalg.norm(complete[-1] - complete[0])
    if not 0.075 <= length <= 0.18:
        raise ValueError("Expected a tool between 75 and 180 mm long")
    fraction = np.linalg.norm(first[1] - first[0]) / length
    if not 0.03 < fraction < 0.97:
        raise ValueError("Expected a distinct seam between the two ends")
    delta = first[-1] - first[0]
    if np.linalg.norm(delta) < 0.002:
        raise ValueError("The initial tool axis is unresolved")
    slope = delta[2] / np.linalg.norm(delta)
    tilt = np.arcsin(slope) if len(first) == 3 and abs(slope) > 0.2 else 0.0
    start_yaw = np.arctan2(delta[1], delta[0])
    final_yaw = np.arctan2(last[-1, 1] - last[0, 1], last[-1, 0] - last[0, 0])
    tip = last[0] if len(last) == 3 else last[0] - (last[1] - last[0]) * (fraction / (1 - fraction))
    start = np.r_[
        _rim(views),
        radius,
        length,
        fraction,
        first[0],
        start_yaw,
        tilt,
        tip,
        final_yaw,
        np.zeros(4),
    ]
    spread = np.r_[
        [0.03, 0.03, 0.03, 0.025],  # Rim center and radius
        [0.004, 0.025, min(0.18, 0.85 * fraction)],  # Tool radius, length and seam fraction
        [0.03, 0.03, 0.03, 0.6, 0.35 if tilt else 1e-7],  # Initial tip, yaw and tilt
        [0.035, 0.035, 0.02, 0.5],  # Deposited tip and yaw
        np.full(4, shift),  # Per-camera horizontal and vertical offsets in pixels
    ]

    def residual(x):
        initial, deposited = _stations(x)
        errors = [(x[4] - radius) / 0.003, (x[5] - length) / 0.02]
        for v, offset in zip(views, x[16:].reshape(2, 2)):
            p = v["projection"]
            errors.extend(0.5 * lean._circle_error(v["rim"] - offset, p, x[:2], x[2], x[3]))
            for label, points in (("initial", initial), ("deposited", deposited)):
                marks = v[label]
                visible = np.isfinite(marks[:, 0])
                errors.extend((lean._project(points[visible], p) - marks[visible] + offset).ravel())
            normal = np.cross(initial[2] - initial[0], initial[1] - v["origin"])
            normal /= max(np.linalg.norm(normal), 1e-12)
            chord = lean._project(initial[1] + x[4] * np.array([-normal, normal]), p)
            errors.append(np.linalg.norm(chord[0] - chord[1]) - v["width"])
            errors.extend(0.55 * offset)
        return errors

    fit = least_squares(
        residual,
        start,
        bounds=(start - spread, start + spread),
        loss="soft_l1",
        f_scale=1.5,
    )
    return fit.x, float(np.median(abs(fit.fun)))


def _compare(view, rim, before, after, x):
    import cv2

    keep, lip = view["visible"], view["held_rim"]
    result = {"camera": view["camera"], "frames": view["frames"], "improves": False}
    if keep.sum() < 2 or len(lip) < 6:
        return result
    p = view["projection"]
    edge = lean._project(rim, p).astype(np.float32)
    ring = float(np.mean(abs(lean._circle_error(lip, p, x[:2], x[2], x[3]))))
    box = float(np.mean([abs(cv2.pointPolygonTest(edge, tuple(q), True)) for q in lip]))

    def error(rest):
        ends = np.asarray(rest["endpoints_m"])
        fractions = np.array([0, x[6], 1])[keep, None]
        stations = [a + (b - a) * fractions for a, b in (ends, ends[::-1])]
        return min(
            float(np.linalg.norm(lean._project(q, p) - view["held_tool"][keep], axis=1).mean()) for q in stations
        )

    old, new = error(before), error(after)
    result.update(marker_before_px=old, marker_after_px=new, rim_before_px=box, rim_after_px=ring)
    result["improves"] = box - ring > 1 and old - new > 1
    return result


def refine_bowl(inputs, tree, scene, prompt, retry):
    """Fit a supported flat or leaning tool and verify it on the independent frame."""
    from .demo_tool_priors import _values

    table, _, _, parent_rim = lean._scene(tree)
    views = _views(inputs, prompt)
    prior = float(prompt.get("radius_m", 0.0075))
    if not 0.004 <= prior <= 0.014:
        raise ValueError("Supply a radius prior between 4 and 14 mm")
    x, error = _fit(views, prior, 1e-7)
    check, _ = _fit(views, prior, 4.0)
    xy, top, rim, radius = x[:2], x[2], x[3], x[4]
    floor = x[14] - radius
    sensitivity = float(abs(check[14] - check[4] - floor))
    initial, deposited = _stations(x)
    result = {
        "state": "original",
        "reason": "inconsistent bowl dimensions or support",
        "fit_error_px": error,
        "initial_m": initial.tolist(),
        "deposited_m": deposited.tolist(),
        "support_sensitivity_m": sensitivity,
        "radius_prior_m": prior,
        "tabletop_m": float(floor),
    }
    if (
        sensitivity >= 0.006
        or error > 3
        or not 0.025 < top - floor < 0.125
        or x[11] >= 0.25
        or not 0.003 < radius < 0.018
        or not 0 < x[6] < 1
        or not 0.075 <= x[5] <= 0.18
        or not 0.035 <= rim <= 0.115
    ):
        return result
    ends = initial[[0, 2]].copy()
    if abs(x[11]) < 0.25:
        footprint = np.linalg.norm(ends[:, :2] - xy, axis=1).max() + radius + 0.004
        base = float(np.clip(footprint, 0.65 * rim, 0.96 * rim))
        thickness = lean._wall_thickness(base, rim)
        bottom = max(floor, ends[:, 2].mean() - radius - thickness)
        ends[:, 2] = bottom + thickness + radius
    else:
        base = 0.68 * rim
        thickness = lean._wall_thickness(base, rim)
        bottom = max(floor, ends[:, 2].min() - radius * np.cos(x[11]) - thickness)
        vessel = np.r_[xy, bottom, rim, base, top - bottom, np.zeros(4)]
        for view in views:
            view["marker"] = view["initial"][:2]
        params, ends = lean._fit_rod(views, vessel, x[5], radius)
        radius = params[4]
    foot = float(bottom - floor)
    center, size = _values(table, "pos", 3), _values(table.find("geom"), "size", 3)
    if (
        foot > 0.030
        or top - bottom <= thickness
        or np.any(abs(center[:2] - xy) + base > size[:2])
        or np.any(abs(deposited[:, :2] - center[:2]) + radius > size[:2])
    ):
        return result
    spec = {
        "center_xy_m": xy.tolist(),
        "support_z_m": float(bottom),
        "base_radius_m": float(base),
        "rim_radius_m": float(rim),
        "height_m": float(top - bottom),
    }
    before = lean._rest(scene)
    result.update(lean._install_holder(tree, scene, spec, ends, radius, retry, foot))
    comparisons = [_compare(v, parent_rim, before, result["passive"], x) for v in views]
    result.update(
        holder=spec,
        foot_height_m=foot,
        comparison=comparisons,
        reason="inconclusive image or gravity check",
    )
    if result["aperture"]["passed"] and result["passive"]["passed"] and all(v["improves"] for v in comparisons):
        result.update(state="revised", reason="supported bowl extraction confirmed in both views")
        if "support_profile" in prompt:
            from ._support_profile import refine_support

            if abs(x[11]) > 1e-5 or any(not np.isfinite(v["deposited"]).all() for v in views):
                result["support_profile"] = {"accepted": False, "reason": "need a flat tool and visible deposit"}
            else:
                seed = np.r_[x[5], x[4], initial[[0, 2]].mean(0), x[10], deposited[[0, 2]].mean(0), x[15]]
                refine_support(inputs, prompt["support_profile"], (initial, deposited), seed, scene, result)
    return result
