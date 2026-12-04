# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Source-camera scoring and engineering priors for partially observed tools."""

import json
import re

import numpy as np

PRIORS = {
    "pen": (0.137, 0.0045, 0.090, 0.165, 0.0030, 0.0065),
    "marker": (0.133, 0.0075, 0.085, 0.175, 0.0045, 0.0105),
    "glue stick": (0.094, 0.0125, 0.063, 0.130, 0.009, 0.018),
}


def camera_frames(folder):
    "Read two fit and two validation times from each real, calibrated camera."
    import cv2

    cv2.setNumThreads(1)
    calibration = json.loads((folder / "cameras.json").read_bytes())
    times = json.loads((folder / "timestamps.json").read_bytes())
    for name in ("ext1", "ext2"):
        series = np.asarray(times[name], dtype=float)
        if (
            series.ndim != 1
            or len(series) < 4
            or not np.isfinite(series).all()
            or np.any(np.diff(series) < 0)
        ):
            raise ValueError(f"{name} requires at least four ordered finite timestamps")
    start = max(times[name][0] for name in ("ext1", "ext2"))
    stop = min(times[name][-1] for name in ("ext1", "ext2"))
    if start >= stop:
        raise ValueError("The two exterior camera streams must overlap")
    views = []
    for name in ("ext1", "ext2"):
        camera = calibration[name]
        camera_to_base = np.array(camera["pose_camera_to_base"])
        if camera_to_base.shape != (4, 4) or not np.isfinite(camera_to_base).all():
            raise ValueError(f"{name} needs a finite 4×4 camera-to-base pose")
        if min(camera["width"], camera["height"], camera["fx"], camera["fy"]) <= 0:
            raise ValueError(f"{name} needs positive dimensions and focal lengths")
        scale = min(1.0, 800 / camera["width"])
        scaled_shape = (round(camera["width"] * scale), round(camera["height"] * scale))
        intrinsics = np.array(
            [
                [camera["fx"] * scale, 0, camera["cx"] * scale],
                [0, camera["fy"] * scale, camera["cy"] * scale],
                [0, 0, 1.0],
            ]
        )
        capture = cv2.VideoCapture(str(folder / (name + ".mp4")))
        frames = []
        indices = []
        try:
            for fraction in (0.025, 0.085, 0.87, 0.955):
                index = int(np.argmin(abs(np.array(times[name]) - (start + fraction * (stop - start)))))
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok or frame.shape[:2] != (camera["height"], camera["width"]):
                    raise ValueError(f"{name} frame {index} is missing or disagrees with its calibration")
                frames.append(cv2.resize(frame, scaled_shape, interpolation=cv2.INTER_AREA))
                indices.append(index)
        finally:
            capture.release()
        if len(set(indices)) != 4:
            raise ValueError(f"{name} requires four distinct source frames")
        phases = []
        for i in (0, 1):
            early = cv2.GaussianBlur(frames[i], (3, 3), 0.68)
            late = cv2.GaussianBlur(frames[2 + i], (3, 3), 0.68)
            delta = np.max(np.abs(early.astype(float) - late.astype(float)), axis=2)
            gray = cv2.cvtColor(early, cv2.COLOR_BGR2GRAY).astype(np.float32)
            phases.append(
                dict(
                    image=early,
                    delta=np.clip(delta / 65, 0, 1).astype(np.float32),
                    dx=cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
                    dy=cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
                )
            )
        views.append(
            dict(
                P=intrinsics @ np.linalg.inv(camera_to_base)[:3],
                camera=camera_to_base[:3, 3],
                phases=phases,
                indices=indices,
                shape=scaled_shape,
            )
        )
    return views


def propose(family, geometry, source):
    "Generate contact-supported, metric hypotheses from the original measured workspace and class priors."
    nominal_length, nominal_radius, min_length, max_length, min_radius, max_radius = PRIORS[family]
    data = geometry["moved"]
    measure = data["measured_geometry"]
    seed = np.array(measure["centre"])
    peak = np.array(measure.get("peak", seed))
    support_z = data["rest_support_z_m"]
    prior_length, prior_width, prior_height = data["dimensions_m"]
    lengths = np.unique(
        np.round(
            [nominal_length, 0.6 * nominal_length + 0.4 * np.clip(prior_length, min_length, max_length)], 4
        )
    )
    radii = np.unique(
        np.round(
            [
                nominal_radius,
                0.65 * nominal_radius
                + 0.35 * np.clip(min(prior_width, prior_height) / 2, min_radius, max_radius),
            ],
            5,
        )
    )
    candidates = []

    def emit(mode, point, axis, length, radius, prior):
        candidates.append(
            (mode, np.asarray(point), np.asarray(axis), float(length), float(radius), float(prior))
        )

    yaw = measure.get("yaw", 0)
    azimuths = np.unique(np.round(np.r_[np.arange(0, np.pi, np.pi / 12), yaw % np.pi], 4))
    if source is None:
        xy_seeds = [seed[:2]]
        if np.linalg.norm(peak[:2] - seed[:2]) <= 0.068:
            xy_seeds.append(peak[:2])
        origin = np.unique(
            np.round(
                [
                    center_xy + shift
                    for center_xy in xy_seeds
                    for shift in (
                        [0, 0],
                        [0.016, 0],
                        [-0.016, 0],
                        [0, 0.016],
                        [0, -0.016],
                        [0.017, 0.017],
                        [0.017, -0.017],
                        [-0.017, 0.017],
                        [-0.017, -0.017],
                    )
                ],
                5,
            ),
            axis=0,
        )
        for length in lengths:
            for radius in radii:
                for center_xy in origin:
                    distance = np.linalg.norm(center_xy - seed[:2])
                    size_penalty = 0.18 * abs(np.log(length / nominal_length)) + 0.12 * abs(
                        np.log(radius / nominal_radius)
                    )
                    prior = 0.036 - 0.49 * distance - size_penalty * 0.15
                    for yaw in azimuths:
                        emit(
                            "horizontal",
                            np.r_[center_xy, support_z + radius],
                            [np.cos(yaw), np.sin(yaw), 0.0],
                            length,
                            radius,
                            prior,
                        )
                    if family in ("glue stick", "marker"):
                        # A flat cap can support an upright body. Apply a lower blind prior than lying flat for markers.
                        emit(
                            "standing",
                            np.r_[center_xy, support_z + length / 2],
                            [0, 0, 1.0],
                            length,
                            radius,
                            prior + (0.014 if family == "glue stick" else -0.038),
                        )
    else:
        source_center, bottom, top, half_length, half_width, source_yaw = source
        for length in lengths:
            for radius in radii:
                for angle in np.arange(0, 2 * np.pi, np.pi / 10):
                    horizontal_axis = np.array([np.cos(angle), np.sin(angle)])
                    delta = angle - source_yaw
                    wall_distance = min(
                        half_length / max(abs(np.cos(delta)), 1e-4),
                        half_width / max(abs(np.sin(delta)), 1e-4),
                    )
                    for shift in (-0.45, 0, 0.45):
                        if wall_distance <= 1.65 * radius:
                            continue
                        # The visible stem may rest at either side of its support. The lower end is on the measured floor.
                        lower_xy = source_center + horizontal_axis * shift * (wall_distance - radius)
                        floor = bottom + radius
                        on_lip = source_center + horizontal_axis * (wall_distance - 1.2 * radius)
                        height = max(0.004, top - floor)
                        slope = np.r_[on_lip - lower_xy, height]
                        slope /= np.linalg.norm(slope)
                        lower = np.r_[lower_xy, floor]
                        core = length - 2 * radius
                        upper = lower + slope * core
                        center = (lower + upper) / 2
                        if upper[2] >= top - 0.01:
                            credit = (
                                0.037
                                - 0.28 * np.linalg.norm(center[:2] - seed[:2])
                                - 0.12 * abs(length - nominal_length)
                            )
                            emit("leaning in source", center, slope, length, radius, credit)
                    # Short objects can rest on the floor of a wider bowl.
                    if 2 * wall_distance >= length + 2 * radius:
                        table_xy = source_center + np.clip(
                            seed[:2] - source_center, -0.22 * wall_distance, 0.22 * wall_distance
                        )
                        emit(
                            "horizontal in source",
                            np.r_[table_xy, bottom + radius],
                            [*horizontal_axis, 0.0],
                            length,
                            radius,
                            0.015 - 0.2 * np.linalg.norm(table_xy - seed[:2]),
                        )
                for center_xy in (
                    source_center,
                    source_center
                    + 0.5 * (np.clip(seed[:2] - source_center, -half_length * 0.55, half_length * 0.55)),
                ):
                    emit(
                        "standing in source",
                        np.r_[center_xy, bottom + length / 2],
                        [0, 0, 1.0],
                        length,
                        radius,
                        0.027 - 0.30 * np.linalg.norm(center_xy - seed[:2]),
                    )
    return candidates


def projected(projection, points):
    "Project metric points to image coordinates and optical depth."
    homogeneous = points @ projection[:, :3].T + projection[:, 3]
    return homogeneous[..., :2] / homogeneous[..., 2:], homogeneous[..., 2]


def sample(image, pixels):
    "Sample different candidate centre lines without a per-pixel Python loop."
    import cv2

    # cv::remap supports fewer than 32767 entries per dimension. Keep two-dimensional row tiles.
    return cv2.remap(
        image,
        pixels[:, :, 0].astype(np.float32),
        pixels[:, :, 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def source_color(label, photo, reference):
    "Evaluate color agreement with the observed solid and an explicitly named source color."
    import cv2

    words = re.findall(r"\b(red|green|blue|orange|black|white)\b", label.lower())
    bgr = photo.astype(float)
    reference = np.array(reference)[::-1] * 255
    measured = np.exp(-0.5 * (np.linalg.norm(bgr - reference[None, None, :], axis=2) / 80) ** 2)
    if not words:
        return measured
    hsv = cv2.cvtColor(photo.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(float)
    hue_observed, saturation, value = hsv[:, :, 0], hsv[:, :, 1] / 255, hsv[:, :, 2] / 255
    color_scores = []
    for word in words:
        if word == "black":
            score = np.clip((0.52 - value) / 0.34, 0, 1)
        elif word == "white":
            score = np.clip((value - 0.46) / 0.38, 0, 1) * np.clip((0.5 - saturation) / 0.38, 0, 1)
        else:
            hue = {"red": 0, "orange": 12, "blue": 111, "green": 61}[word]
            distance = abs(hue_observed - hue)
            distance = np.minimum(distance, 180 - distance)
            score = np.exp(-0.5 * (distance / 13) ** 2) * np.minimum(1, saturation / 0.46)
        color_scores.append(score)
    return 0.28 * measured + 0.72 * np.maximum.reduce(color_scores)


def evidence(candidates, views, label, rgb):
    "Score observed movement, paired silhouette edges and color across both real exterior cameras."
    centre = np.vstack([radius_offset[1] for radius_offset in candidates])
    axis = np.vstack([radius_offset[2] for radius_offset in candidates])
    length = np.array([radius_offset[3] for radius_offset in candidates])
    radius = np.array([radius_offset[4] for radius_offset in candidates])
    fractions = np.linspace(-0.40, 0.40, 13)
    axis_points = centre[:, None, :] + axis[:, None, :] * length[:, None, None] * fractions[None, :, None]
    all_scores = []
    all_motion = []
    all_edge = []
    for view in views:
        centerline, depth = projected(view["P"], axis_points)
        side = np.cross(axis, centre - view["camera"])
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-8)
        radius_offset = radius[:, None, None] * side[:, None, :]
        left, _ = projected(view["P"], axis_points - radius_offset)
        right, _ = projected(view["P"], axis_points + radius_offset)
        inside_left, _ = projected(view["P"], axis_points - 0.58 * radius_offset)
        inside_right, _ = projected(view["P"], axis_points + 0.58 * radius_offset)
        outside_left, _ = projected(view["P"], axis_points - 2.25 * radius_offset)
        outside_right, _ = projected(view["P"], axis_points + 2.25 * radius_offset)
        normal = right - left
        norm = np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-6)
        normal /= norm
        visible = (
            (depth > 0.08)
            & (outside_left[:, :, 0] > 1)
            & (outside_right[:, :, 0] > 1)
            & (outside_left[:, :, 1] > 1)
            & (outside_right[:, :, 1] > 1)
            & (outside_left[:, :, 0] < view["shape"][0] - 2)
            & (outside_right[:, :, 0] < view["shape"][0] - 2)
            & (outside_left[:, :, 1] < view["shape"][1] - 2)
            & (outside_right[:, :, 1] < view["shape"][1] - 2)
        )
        scores = []
        motions = []
        edges = []
        for phase in view["phases"]:
            center_colors = sample(phase["image"], centerline)
            interior = 0.5 * (
                sample(phase["image"], inside_left).astype(float)
                + sample(phase["image"], inside_right).astype(float)
            )
            color = source_color(label, np.uint8(0.5 * center_colors + 0.5 * interior), rgb)
            moving_pixels = sample(phase["delta"], centerline)
            outer = 0.5 * (sample(phase["delta"], outside_left) + sample(phase["delta"], outside_right))
            motion = np.clip(0.65 * moving_pixels + 0.52 * (moving_pixels - outer), 0, 1)

            def edge(pxy):
                grad = sample(phase["dx"], pxy) * normal[:, :, 0] + sample(phase["dy"], pxy) * normal[:, :, 1]
                return np.minimum(1, abs(grad) / 185.0)

            paired_edges = 0.5 * (edge(left) + edge(right))
            contrast = np.minimum(
                1,
                0.5
                * (
                    np.linalg.norm(interior - sample(phase["image"], outside_left), axis=2)
                    + np.linalg.norm(interior - sample(phase["image"], outside_right), axis=2)
                )
                / 74,
            )
            pointscore = visible * (0.42 * motion + 0.26 * paired_edges + 0.17 * color + 0.15 * contrast)
            # A receiving cup may hide the lower stem. Count the best partial span and retain all-sample coverage.
            candidate_score = 0.60 * np.sort(pointscore, axis=1)[:, -7:].mean(1) + 0.40 * pointscore.mean(1)
            scores.append(candidate_score)
            motions.append((motion * visible).mean(1))
            edges.append((paired_edges * visible).mean(1))
        all_scores.append(scores)
        all_motion.append(motions)
        all_edge.append(edges)
    return np.array(all_scores), np.array(all_motion), np.array(all_edge)
