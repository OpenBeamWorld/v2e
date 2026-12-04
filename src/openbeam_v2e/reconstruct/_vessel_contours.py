# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Image evidence for a metric frustum projected into one video camera."""

import numpy as np

_ANGLES = np.arange(48) * 2 * np.pi / 48
_RADIAL = np.column_stack([np.cos(_ANGLES), np.sin(_ANGLES)])


def _sample(image, uv):
    import cv2

    return cv2.remap(
        image,
        uv[:, :, 0].astype("float32"),
        uv[:, :, 1].astype("float32"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _project(projection, xy, z):
    xyz = np.concatenate((xy, np.broadcast_to(z, xy.shape[:2])[:, :, None]), axis=2)
    q = xyz @ projection[:, :3].T + projection[:, 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        # Keep nonvisible candidate points outside the image for the coverage gate.
        return np.where(q[:, :, 2:3] > 0, q[:, :, :2] / q[:, :, 2:3], -1e6)


def _unit_xy(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=2, keepdims=True), 1e-7)


def _surface_color(pixels, label):
    import cv2

    if "white" not in label and "blue" not in label:
        return np.ones(pixels.shape[:2])
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV).astype(float)
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1] / 255, hsv[:, :, 2] / 255
    if "white" in label:
        return np.clip((value - 0.36) / 0.46, 0, 1) * np.clip((0.55 - saturation) / 0.43, 0, 1)
    return np.exp(-0.5 * ((hue - 103) / 17.0) ** 2) * np.clip(saturation / 0.28, 0, 1)


def _gradient(frame, points, normal):
    dx = _sample(frame["dx"], points)
    dy = _sample(frame["dy"], points)
    return np.minimum(1, abs(dx * normal[:, :, 0] + dy * normal[:, :, 1]) / 145)


def _contrast(image, inside, outside):
    difference = _sample(image, inside).astype(float) - _sample(image, outside).astype(float)
    return np.minimum(1, np.linalg.norm(difference, axis=2) / 59)


def contour_features(candidates, view, label):
    """Return the rim, bottom, sides, color, stationary-pixel and visible-rim scores at each time."""
    xy = candidates[:, :2]
    center = xy[:, None, :]
    radius = candidates[:, 2, None, None]
    height = candidates[:, 3, None]
    taper = candidates[:, 4, None, None]
    z = candidates[:, 5, None]
    projection = view["projection"]

    def ring(r, level):
        return _project(projection, center + r * _RADIAL, level)

    top = ring(radius, z + height)
    top_normal = _unit_xy(ring(radius + 0.002, z + height) - top)
    top_outside, top_inside = ring(radius + 0.007, z + height), ring(radius - 0.007, z + height)
    base_radius = radius * taper
    bottom = ring(base_radius, z)
    bottom_outside, bottom_inside = ring(base_radius + 0.006, z), ring(base_radius - 0.006, z)
    bottom_normal = _unit_xy(bottom_outside - bottom_inside)
    middle = ring(radius * (taper + 0.56 * (1 - taper)), z + 0.56 * height)

    # Facing arcs contribute to the lower outline. Only tangent arcs define exterior sides.
    toward_camera = view["origin"][:2] - xy
    toward_camera /= np.maximum(np.linalg.norm(toward_camera, axis=1)[:, None], 1e-12)
    facing = toward_camera @ _RADIAL.T
    front = facing > 0.08
    tangent = _RADIAL[np.argsort(abs(facing), axis=1)[:, :4]]
    side_points, outside_points = [], []
    for fraction in (0.22, 0.42, 0.66, 0.83):
        side_xy = center + radius * (taper + fraction * (1 - taper)) * tangent
        level = z + fraction * height
        side_points.append(_project(projection, side_xy, level))
        outside_points.append(_project(projection, side_xy + 0.004 * tangent, level))
    sides = np.concatenate(side_points, axis=1)
    side_normals = _unit_xy(np.concatenate(outside_points, axis=1) - sides)
    width, height_px = view["size"]
    visible = (
        (top[:, :, 0] >= 1)
        & (top[:, :, 0] < width - 2)
        & (top[:, :, 1] >= 1)
        & (top[:, :, 1] < height_px - 2)
    )
    front_visible = front & visible
    num_front_visible = np.maximum(1, front_visible.sum(1))
    scores = []
    for frame in view["phases"]:
        image = frame["image"]
        rim_edge = 0.59 * _gradient(frame, top, top_normal) + 0.41 * _contrast(image, top_outside, top_inside)
        base_edge = 0.56 * _gradient(frame, bottom, bottom_normal) + 0.44 * _contrast(
            image, bottom_outside, bottom_inside
        )
        colors = _surface_color(_sample(image, middle), label)
        stationary = (_sample(frame["stable"], middle) * front).sum(1) / np.maximum(1, front.sum(1))
        scores.append(
            np.column_stack(
                [
                    (rim_edge * visible).mean(1),
                    (base_edge * front_visible).sum(1) / num_front_visible,
                    _gradient(frame, sides, side_normals).mean(1),
                    (colors * front_visible).sum(1) / num_front_visible,
                    stationary,
                    visible.mean(1),
                ]
            )
        )
    return np.stack(scores)
