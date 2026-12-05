# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Test the shape of an unscaled rigid block in three independent views."""
from itertools import permutations, product

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

_CORNERS = np.array(list(product((-.5, .5), repeat=3)))


def _cycles():
    # A six-sided outline walks six edges and visits each axis twice.
    # Cube symmetry fixes the first two axes. Keep both winding choices.
    for path in sorted(set(permutations([0, 1, 2, 0, 1, 2]))):
        if path[:2] != (0, 1):
            continue
        for start in (0, 1):
            indices = [start]
            for axis in path:
                indices.append(indices[-1] ^ (1 << axis))
            if len(set(indices)) == 6:
                yield _CORNERS[indices[:-1]]


def _outline(rgb):
    import cv2

    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 32:
        raise ValueError("expected an RGB byte image at least 32 by 32 pixels")
    background = np.median(rgb[::8, ::8], axis=(0, 1))
    contrast = np.abs(rgb.astype(np.int16) - background.astype(np.int16)).max(axis=2)
    if np.mean(contrast > 8) > .36:
        raise ValueError("the solid requires a uniform background")
    foreground = np.uint8(contrast > 46)
    count, ids, areas, _ = cv2.connectedComponentsWithStats(foreground)
    if count == 1:
        raise ValueError("no foreground")
    mask = np.uint8(ids == 1 + areas[1:, -1].argmax())
    if not .015 < mask.mean() < .35 or mask.sum() < .98 * foreground.sum():
        raise ValueError("expected a single isolated solid")
    if mask[8:-8, 8:-8].sum() != mask.sum():
        raise ValueError("outline touches image border")
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    if mask.sum() < cv2.contourArea(hull) * .985:
        raise ValueError("outline must be convex")
    perimeter = cv2.arcLength(hull, True)
    for tolerance in np.linspace(.003, .021, 50):
        edges = cv2.approxPolyDP(hull, perimeter * tolerance, True)
        if len(edges) == 6:
            return mask, edges[:, 0, :].astype(float)
    raise ValueError("six projected edges required")


def _pose(observation, focal):
    import cv2

    mask, pixels = observation
    height, width = mask.shape
    intrinsics = np.array([[width * focal, 0, width / 2], [0, width * focal, height / 2], [0, 0, 1]])
    fits = []
    for corners in _cycles():
        ok, rot, pos = cv2.solvePnP(corners, pixels, intrinsics, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or pos[2, 0] < 1:
            continue
        rot, pos = cv2.solvePnPRefineLM(corners, pixels, intrinsics, None, rot, pos)
        image = cv2.projectPoints(corners, rot, pos, intrinsics, None)[0][:, 0, :]
        error = float(((image - pixels)**2).mean())
        if pos[2, 0] >= 1 and np.isfinite(error):
            fits.append((error, rot, pos, intrinsics))
    if not fits:
        raise ValueError("no camera pose explains this outline")
    return min(fits, key=lambda fit: fit[0])


def _overlap(mask, solids, pose):
    import cv2

    _, rotation, translation, camera = pose
    pixels = cv2.projectPoints(solids.reshape(-1, 3), rotation, translation, camera, None)[0]
    cover = np.zeros_like(mask)
    for box in np.rint(pixels.reshape(-1, 8, 2)).astype(np.int32):
        cv2.fillConvexPoly(cover, cv2.convexHull(box), 1)
    return float(np.sum(cover & mask) / np.sum(cover | mask))


def verify_cube_shape(rgb_views, centers, half_extents) -> dict:
    """Compare a unit cube to a measured compound in three isolated RGB views.

    Boxes share XYZ axes and length units. Views 0 and 2 estimate a shared
    perspective focal ratio. Only the camera pose is fitted on view 1.
    Returns silhouette overlap, RGB and agreement, without an absolute scale.
    Requires the checkerboard extra.
    """
    import cv2

    if len(rgb_views) != 3:
        raise ValueError("two training views and an independent middle view required")
    centers = np.asarray(centers, dtype=float)
    half = np.asarray(half_extents, dtype=float)
    if (centers.ndim != 2 or centers.shape[1] != 3 or centers.shape != half.shape
            or centers.size == 0 or not np.isfinite([centers, half]).all() or np.any(half <= 0)):
        raise ValueError("expected finite matching N by 3 box centers and positive half extents")
    compound = centers[:, None] + 2 * _CORNERS * half[:, None]
    low, high = compound.min((0, 1)), compound.max((0, 1))
    if not np.isfinite(high - low).all() or (high <= low).any():
        raise ValueError("box extents cannot be resolved")
    compound = (compound - (low / 2 + high / 2)) / (high - low).max()

    images = [np.asarray(view) for view in rgb_views]
    observations = [_outline(image) for image in images]
    if np.array_equal(observations[0][0], observations[2][0]):
        raise ValueError("training silhouettes must be distinct")
    focal = minimize_scalar(
        lambda f: sum(_pose(observations[i], f)[0] for i in (0, 2)),
        bounds=(.45, 1.65), method="bounded",
    ).x
    orientations = Rotation.create_group("O").as_matrix()
    overlap, prior, colors, directions, errors = [], [], [], [], []
    for rgb, observation in zip(images, observations):
        mask, _ = observation
        pose = _pose(observation, focal)
        loss, rot, pos, _ = pose
        # The cube looks identical under axis permutations and sign changes.
        direction = (cv2.Rodrigues(rot)[0].T @ pos).ravel()
        directions.append(np.sort(np.abs(direction / np.linalg.norm(direction))))
        overlap.append(_overlap(mask, _CORNERS, pose))
        prior.append(max(_overlap(mask, compound @ r, pose) for r in orientations))
        colors.append(np.median(rgb[mask > 0], axis=0) / 255)
        errors.append(float(np.sqrt(2 * loss)))
    separation = min(np.degrees(np.arccos(np.clip(directions[1] @ directions[i], -1, 1)))
                     for i in (0, 2))
    return {
        "accepted": bool(separation >= 10 and min(overlap) >= .96 and np.mean(overlap) - np.mean(prior) >= .03),
        "projections": overlap,
        "prior_preserving_aspect": prior,
        "fit_views": [0, 2],
        "held_shape_view": 1,
        "held_view_separation_deg": float(separation),
        "vertex_rmse_px": errors,
        "focal_image_width_ratio": float(focal),
        "rgb": np.mean(colors, axis=0).tolist(),
    }
