# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Recover a rod hidden by a mug using its visible tip and its length after extraction."""

from xml.etree import ElementTree as ET

import numpy as np

from ._banded_tool import _project
from .cuboid_comparison import _points
from .round_vessel import (
    _video_frames,
    _wall_thickness,
    add_round_shell,
    check_round_shell,
)


def _held_points(images, points):
    """Track initial, visible landmarks forward and back to reject lost correspondences."""
    import cv2

    a, b = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images[:2]]
    points = np.asarray(points, np.float32).reshape(-1, 1, 2)
    q, valid, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(15, 15), maxLevel=2)
    returned, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(15, 15), maxLevel=2)
    ok = (valid.ravel() != 0) & (reverse.ravel() != 0) & (np.max(abs(returned - points), axis=(1, 2)) < 1)
    return q[:, 0], ok


def _read_views(inputs, prompt):
    views = []
    airborne = np.asarray(prompt.get("airborne_fractions", []), dtype=float)
    if airborne.shape != (0,) and (airborne.shape != (2,) or not (0.09 < airborne[0] < airborne[1] < 0.975)):
        raise ValueError("Choose two distinct airborne observations between the check and deposition")
    for camera, matrix, origin, size, indices, images in _video_frames(inputs, (0.02, 0.09, *airborne, 0.975)):
        annotation = prompt[camera]
        view = {"camera": camera, "projection": matrix, "frames": indices, "origin": origin}
        for kind in ("rim", "base", "marker", "deposited", "deposited_anchors"):
            raw = annotation.get(kind)
            if raw is None and kind in ("base", "deposited", "deposited_anchors"):
                view[kind] = None
                continue
            points = _points(raw, 2, kind, count=2 if kind in ("marker", "deposited") else None)
            if np.any(points < 0) or np.any(points >= size):
                raise ValueError(f"{camera}: {kind} outside the calibrated frame")
            if kind in ("marker", "deposited") and np.linalg.norm(points[1] - points[0]) < 5:
                raise ValueError("Supply distinct tool landmarks")
            if kind in ("rim", "base") and len(points) < (6 if kind == "rim" else 3):
                raise ValueError("Supply six points on the rim and three on each observed base arc")
            view[kind] = points
        if len(airborne):
            trailing = np.asarray(annotation.get("trailing", []), dtype=float)
            if (
                trailing.shape != (2, 2, 2)
                or not np.isfinite(trailing).all()
                or np.any(trailing < 0)
                or np.any(trailing >= size)
                or np.min(np.linalg.norm(trailing[:, 1] - trailing[:, 0], axis=1)) < 5
            ):
                raise ValueError("Mark the same seam and the tail on both airborne frames")
            view["trailing"] = trailing
        elif "trailing" in annotation:
            raise ValueError("Supply airborne_fractions for the two trailing section measurements")
        q, ok = _held_points(images, np.vstack((view["marker"], view["rim"])))
        view["held_marker"] = q[:2] if ok[:2].all() else None
        view["held_rim"] = q[2:][ok[2:]]
        views.append(view)
    if np.linalg.norm(views[0]["origin"] - views[1]["origin"]) < 0.01:
        raise ValueError("The calibrated cameras need a stereo baseline")
    if not any(v["base"] is not None for v in views):
        raise ValueError("Supply a visible base arc in at least one view")
    if not len(airborne) and not any(v["deposited"] is not None for v in views):
        raise ValueError("Supply the full deposited tool or two observations of its airborne trailing section")
    return views


def _triangulate(views, pixels):
    rays = [v["projection"][:2] - p[:, None] * v["projection"][2] for v, p in zip(views, pixels)]
    system = np.vstack(rays)
    point, _, rank, _ = np.linalg.lstsq(system[:, :3], -system[:, 3], rcond=None)
    if rank < 3 or any(v["projection"][2] @ np.r_[point, 1.0] <= 0 for v in views):
        raise ValueError("Camera landmarks do not triangulate in front of both views")
    return point


def _paired_points(views, landmarks):
    points = np.stack([_triangulate(views, pair) for pair in zip(*landmarks)])
    errors = [
        np.linalg.norm(_project(points, view["projection"]) - observed, axis=1)
        for view, observed in zip(views, landmarks)
    ]
    return points, float(np.max(errors))


def _airborne_lengths(views):
    """Join non-overlapping tool sections at a shared physical seam across times."""
    prefix, error = _paired_points(views, [v["marker"] for v in views])
    length = float(np.linalg.norm(prefix[1] - prefix[0]))
    estimates = []
    for i in range(2):
        tail, residual = _paired_points(views, [v["trailing"][i] for v in views])
        estimates.append(length + float(np.linalg.norm(tail[1] - tail[0])))
        error = max(error, residual)
    return estimates, error


def _circle_error(points, projection, center, z, radius):
    # Project a horizontal unit circle into an ellipse and divide its implicit
    # residual by the gradient norm to measure boundary error in pixels.
    plane = np.column_stack(
        (projection[:, 0] * radius, projection[:, 1] * radius, projection @ np.r_[center, z, 1.0])
    )
    inv = np.linalg.inv(plane)
    ellipse = inv.T @ np.diag([1.0, 1.0, -1.0]) @ inv
    pixels = np.column_stack((points, np.ones(len(points))))
    normal = pixels @ ellipse
    return (normal * pixels).sum(1) / (2 * np.maximum(1e-12, np.linalg.norm(normal[:, :2], axis=1)))


def _fit_holder(views, shift_limit, support=None):
    from scipy.optimize import least_squares

    center = _triangulate(views, [(v["rim"].min(0) + v["rim"].max(0)) / 2 for v in views])
    xy, top = center[:2], center[2]

    def residual(x):
        z, rim, base, height = x[2:6]
        errors = [(rim - base) / 0.010]
        if support is not None:
            errors.append((z - support) / 0.002)
        for view, shift in zip(views, x[6:].reshape(2, 2)):
            projection = view["projection"]
            errors.extend(_circle_error(view["rim"] - shift, projection, x[:2], z + height, rim))
            if view["base"] is not None:
                errors.extend(_circle_error(view["base"] - shift, projection, x[:2], z, base))
            errors.extend(shift * 0.8)
        return errors

    start = np.r_[xy, top - 0.092, 0.043, 0.04, 0.092, np.zeros(4)]
    lower = np.r_[xy - 0.10, top - 0.22, 0.025, 0.025, 0.050, np.full(4, -shift_limit)]
    upper = np.r_[xy + 0.10, top - 0.015, 0.071, 0.071, 0.165, np.full(4, shift_limit)]
    return least_squares(residual, start, bounds=(lower, upper), loss="soft_l1", f_scale=1.5).x


def _lengths(views, vessel, radius):
    # Invert the planar homography at the height of the deposited rod's axis.
    z = vessel[2] + radius
    lengths = []
    for v, shift in zip(views, vessel[6:].reshape(2, 2)):
        if v["deposited"] is None:
            continue
        p = v["projection"]
        inv = np.linalg.inv(np.column_stack((p[:, 0], p[:, 1], p[:, 3] + p[:, 2] * z)))
        ends = np.column_stack((v["deposited"] - shift, np.ones(2))) @ inv.T
        if np.any(ends[:, 2] <= 0):
            raise ValueError("Deposited tool landmarks must project onto the visible tabletop")
        lengths.append(float(np.linalg.norm(np.diff(ends[:, :2] / ends[:, 2:], axis=0))))
    return lengths


def _posture(params, vessel):
    yaw, tilt, across, length, radius = params
    cx, cy, z, rim, base, height = vessel[:6]
    width = _wall_thickness(base, rim)
    direction = np.array([np.cos(yaw), np.sin(yaw)])
    tangent = np.array([-direction[1], direction[0]])
    axis = np.r_[direction * np.sin(tilt), np.cos(tilt)]
    # The lower edge touches the floor. At rim height the tilted shaft has
    # elliptical section with half-span radius / cos(tilt) along its heading.
    low = width + radius * np.sin(tilt)
    along = np.sqrt((rim - width) ** 2 - across**2) - (height - low) * np.tan(tilt) - radius / np.cos(tilt)
    heel = np.r_[np.array([cx, cy]) + direction * along + tangent * across, z + low]
    tip = heel + axis * length
    overflow = np.sqrt((abs(along) + radius * np.cos(tilt)) ** 2 + across**2) - (base - width)
    return np.stack((heel, tip)), overflow


def _marker_error(ends, projection, observed):
    bottom, tip = _project(np.asarray(ends), projection)
    delta = tip - bottom
    normal = np.array([delta[1], -delta[0]]) / max(np.linalg.norm(delta), 1e-9)
    return np.r_[tip - observed[0], (observed[1] - tip) @ normal]


def _fit_rod(views, vessel, length, radius):
    from scipy.optimize import least_squares

    tip = _triangulate(views, [v["marker"][0] for v in views])
    delta = tip[:2] - vessel[:2]
    yaw = np.arctan2(delta[1], delta[0])
    top = vessel[2] + vessel[5]

    def residual(x):
        ends, overflow = _posture(x, vessel)
        observed = [_marker_error(ends, v["projection"], v["marker"]) for v in views]
        buried = top - ends[1, 2] + x[4] * np.sin(x[1])
        return np.r_[
            np.ravel(observed),
            x[2] / 0.006,
            max(0, overflow) / 0.0003,
            (x[3] - length) / 0.003,
            (x[4] - radius) / 0.0006,
            max(0, buried) / 0.0005,
        ]

    start = [yaw, 0.55, 0, length, radius]
    lower = [yaw - 1, 0.07, -0.020, length - 0.020, radius - 0.002]
    upper = [yaw + 1, 1.22, 0.020, length + 0.020, radius + 0.002]
    fit = least_squares(residual, start, bounds=(lower, upper), loss="soft_l1", f_scale=1.5)
    return fit.x, _posture(fit.x, vessel)[0]


def _rest(scene):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    geom, body = model.geom("moved_body").id, model.body("moved").id
    half = model.geom_size[geom, 1]
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CAPSULE:
        half += model.geom_size[geom, 0]

    mujoco.mj_forward(model, data)
    # Keep both physical end identities when a near-horizontal rod rocks
    # through level. Sorting by height at every instant swaps tip and heel.
    if data.geom_xmat[geom].reshape(3, 3)[2, 2] < 0:
        half = -half

    def endpoints():
        axis = data.geom_xmat[geom].reshape(3, 3)[:, 2] * half
        return np.vstack((data.geom_xpos[geom] - axis, data.geom_xpos[geom] + axis))

    first = endpoints()
    for _ in range(int(1.15 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    last = endpoints()
    if not np.isfinite(last).all() or not np.isfinite(data.qvel).all() or any(w.number for w in data.warning):
        raise ValueError("Invalid passive tool dynamics")
    contacts, dimensions = set(), set()
    for contact in data.contact:
        if geom in contact.geom:
            contacts.update(model.geom(int(g)).name for g in contact.geom if g != geom)
            dimensions.add(int(contact.dim))
    drift = float(np.max(np.linalg.norm(last - first, axis=1)))
    speed = float(np.linalg.norm(data.cvel[body, 3:]))
    spin = float(np.linalg.norm(data.cvel[body, :3]))
    supported = any(n.startswith("source_") for n in contacts)
    return {
        "passed": supported and drift < 0.020 and speed < 0.05 and 0.01 * spin < 0.05,
        "endpoints_m": last.tolist(),
        "drift_m": drift,
        "settled_speed_mps": speed,
        "settled_spin_rad_s": spin,
        "contacts": sorted(contacts),
        "contact_dimensions": sorted(dimensions),
    }


def _compare(view, parent_rim, parent, settled, vessel):
    import cv2

    result = {"camera": view["camera"], "frames": view["frames"], "improves": False}
    marker, rim = view["held_marker"], view["held_rim"]
    if marker is None or len(rim) < 6:
        return result
    p = view["projection"]
    old = float(np.linalg.norm(_marker_error(parent["endpoints_m"], p, marker)))
    revised = float(np.linalg.norm(_marker_error(settled["endpoints_m"], p, marker)))
    polygon = _project(parent_rim, p).astype(np.float32)
    distances = [abs(cv2.pointPolygonTest(polygon, tuple(point.astype(float)), True)) for point in rim]
    previous = float(np.mean(distances))
    error = float(np.mean(abs(_circle_error(rim, p, vessel[:2], vessel[2] + vessel[5], vessel[3]))))
    result.update(
        marker_before_px=old,
        marker_after_px=revised,
        rim_before_px=previous,
        rim_after_px=error,
        improves=old - revised > 1 and previous - error > 1,
    )
    return result


def _scene(tree):
    from .demo_tool_priors import _source_box, _values

    source = _source_box(tree)
    table = tree.find("worldbody/body[@name='target']")
    tool = tree.find("worldbody/body[@name='moved']")
    if source is None or table is None or tool is None:
        raise ValueError("Expected a source box, moving rod and target table")
    holder = tree.find("worldbody/body[@name='source']")
    support = table.find("geom[@name='support'][@type='box']")
    geom = tool.find("geom[@name='moved_body']")
    if (
        len(tool) != 2
        or tool.find("freejoint") is None
        or geom is None
        or geom.get("type") not in ("cylinder", "capsule")
        or "fromto" not in geom.attrib
    ):
        raise ValueError("Expected a single free cylinder or capsule")
    if (
        support is None
        or len(table) != 1
        or table.get("mocap") == "true"
        or any(child.tag != "geom" or child.get("type") != "box" for child in holder)
    ):
        raise ValueError("Expected a fixed box table and rectangular holder")
    for element in (table, support):
        if np.any(_values(element, "euler", 3, "0 0 0")) or any(
            tag in element.attrib for tag in ("quat", "zaxis", "xyaxes", "axisangle")
        ):
            raise ValueError("The target table must be horizontal and axis aligned")
    if np.any(_values(support, "pos", 3, "0 0 0")):
        raise ValueError("Expected a centered target table")
    # Use the prior holder's actual outside dimensions for the held-view comparison.
    xy, _, rim_z, _, _, yaw = source
    extent = _values(holder.find("geom[@name='source_floor']"), "size", 3)
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * extent[:2]
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    previous = np.column_stack((corners @ rotation.T + xy, np.full(4, rim_z)))
    return table, holder, tool, previous


def _enable_rolling(holder, tool):
    """Use the explicitly authored angular friction at contacts on both sides."""
    from .demo_tool_priors import _values

    geoms = holder.findall("geom") + tool.findall("geom")
    for geom in geoms:
        if "friction" not in geom.attrib or np.any(_values(geom, "friction", 3) <= 0):
            raise ValueError("Rolling contact needs positive sliding, torsional and rolling coefficients")
    for geom in geoms:
        geom.set("condim", "6")


def _install_holder(tree, scene, spec, ends, radius, retry, foot=0.0):
    """Seat a rod and open frustum on the table, then test its actual compiled contacts."""
    from .demo_tool_priors import _values

    table, holder, tool, _ = _scene(tree)
    position = _values(table, "pos", 3)
    size = _values(table.find("geom"), "size", 3)
    result = {}

    def vector(values):
        return " ".join(format(float(i), ".10g") for i in values)

    material = {
        k: v
        for k, v in holder.find("geom").attrib.items()
        if k in ("rgba", "density", "friction", "solimp", "solref", "priority")
    }
    asset = tree.find("asset")
    if asset is None:
        asset = ET.SubElement(tree.getroot(), "asset")
    thickness = add_round_shell(asset, holder, **spec, material=material)
    if foot > 1e-5:
        ET.SubElement(
            holder,
            "geom",
            type="cylinder",
            name="source_foot",
            size=vector([0.64 * spec["base_radius_m"], foot / 2]),
            pos=vector([0, 0, -(spec["height_m"] + foot) / 2]),
            **material,
        )
    position[2] = spec["support_z_m"] - foot - size[2]
    table.set("pos", vector(position))
    center = ends.mean(axis=0)
    for key in ("quat", "euler", "axisangle", "xyaxes", "zaxis"):
        tool.attrib.pop(key, None)
    tool.set("pos", vector(center))
    geom = tool.find("geom")
    geom.set("fromto", vector((ends - center).ravel()))
    geom.set("size", vector([radius]))
    geom.set("type", "cylinder")
    tree.write(scene, encoding="utf-8", xml_declaration=True)
    aperture = check_round_shell(scene, body_name="source", exclude_body="moved", **spec)
    after = _rest(scene)
    if retry and aperture["passed"] and not after["passed"] and 3 in after["contact_dimensions"]:
        result["before_rolling_contact"] = after
        _enable_rolling(holder, tool)
        tree.write(scene, encoding="utf-8", xml_declaration=True)
        after = _rest(scene)
        after["passed"] = after["passed"] and 6 in after["contact_dimensions"]
    result.update(
        endpoints_m=ends.tolist(),
        radius_m=float(radius),
        wall_prior_m=thickness,
        aperture=aperture,
        passive=after,
    )
    return result


def refine_holder(inputs, scene, prompt):
    """Refine an extracted marker on the staged scene. Inconclusive checks retain the parent."""
    from .demo_tool_priors import _values

    tree = ET.parse(scene)
    retry = prompt.get("retry_rolling_contact", False)
    if not isinstance(retry, bool):
        raise TypeError("retry_rolling_contact must be a boolean")
    if prompt.get("holder") == "shallow":
        from ._shallow_tool import refine_bowl

        return refine_bowl(inputs, tree, scene, prompt, retry)
    table, _, _, parent_rim = _scene(tree)
    views = _read_views(inputs, prompt)
    radius = float(prompt.get("radius_m", 0.0075))
    if not 0.0035 <= radius <= 0.013:
        raise ValueError("Supply a tool radius prior between 3.5 and 13 mm")
    result = {"state": "original", "reason": "inconsistent measured dimensions or support"}
    support = None
    anchors = [v.get("deposited_anchors") for v in views]
    if any(a is not None for a in anchors):
        if any(a is None for a in anchors) or len(anchors[0]) != len(anchors[1]) or len(anchors[0]) < 2:
            raise ValueError("Mark at least two matching deposited tool points in both views")
        xyz, error = _paired_points(views, anchors)
        # The resting shaft axis is one radius above its supporting plane.
        support = float(np.median(xyz[:, 2]) - radius)
        result.update(deposited_points_m=xyz.tolist(), deposited_error_px=error, observed_support_m=support)
        if error > 3 or np.ptp(xyz[:, 2]) >= 0.006 or np.linalg.norm(np.ptp(xyz[:, :2], axis=0)) < 0.05:
            return result
    vessel = _fit_holder(views, 1e-7, support)
    sensitivity = _fit_holder(views, 4.0, support)
    height_error = float(abs(sensitivity[2] - vessel[2]))
    cx, cy, z, rim, base, height = vessel[:6]
    spec = {
        "center_xy_m": [float(cx), float(cy)],
        "support_z_m": float(z),
        "base_radius_m": float(base),
        "rim_radius_m": float(rim),
        "height_m": float(height),
    }
    lengths = _lengths(views, vessel, radius)
    if "trailing" in views[0]:
        airborne, error = _airborne_lengths(views)
        result.update(airborne_lengths_m=airborne, airborne_error_px=error)
        if error > 3:
            return result
        lengths.extend(airborne)
    position = _values(table, "pos", 3)
    size = _values(table.find("geom"), "size", 3)
    result.update(holder=spec, support_sensitivity_m=height_error, observed_lengths_m=lengths, radius_prior_m=radius)
    if (
        height_error >= 0.006
        or (support is not None and abs(z - support) >= 0.006)
        or min(lengths) < 0.075
        or max(lengths) > 0.180
        or np.ptp(lengths) > 0.020
        or np.any(abs(position[:2] - vessel[:2]) + base > size[:2])
    ):
        return result
    params, ends = _fit_rod(views, vessel, np.mean(lengths), radius)
    before = _rest(scene)

    result.update(_install_holder(tree, scene, spec, ends, params[4], retry))
    after, aperture = result["passive"], result["aperture"]
    checks = [_compare(view, parent_rim, before, after, vessel) for view in views]
    result.update(
        comparison=checks,
        reason="insufficient held image improvement or unstable initial pose",
    )
    if aperture["passed"] and after["passed"] and all(v["improves"] for v in checks):
        result.update(state="revised", reason="supported leaning geometry confirmed in both views")
    return result
