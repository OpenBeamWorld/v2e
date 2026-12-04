# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Metric camera calibration from dark cell centres on a rectangular checkerboard."""

from __future__ import annotations

import numpy as np

from openbeam_v2e.perception.interfaces import CalibrationInputs, CameraCalibrator
from openbeam_v2e.reconstruct.calibrate import (
    CalibrationResult, calibrate_from_points, homography_dlt, pose_from_plane_homography,
    refine_camera,
)
from openbeam_v2e.reconstruct.geom import Camera


def _centres(gray):
    import cv2

    centres, edges = [], []
    for level in (70, 95):
        dark = cv2.erode((gray < level).astype(np.uint8), np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if not 15 < cv2.contourArea(contour) < .023 * gray.size:
                continue
            quad = cv2.approxPolyDP(contour, .045 * cv2.arcLength(contour, True), True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            quad = quad.reshape(4, 2).astype(float)
            if (quad < 1).any() or (quad >= np.array(gray.shape[::-1]) - 2).any():
                continue
            a, b, c, d = quad
            try:
                along = np.linalg.solve(np.column_stack((c - a, b - d)), b - a)[0]
            except np.linalg.LinAlgError:
                continue
            centre = a + along * (c - a)
            if any(np.linalg.norm(centre - seen) < 4 for seen in centres):
                continue
            centres.append(centre)
            edges.append(np.column_stack(((b - a + c - d) / 2, (c - b + d - a) / 2)))
    return np.asarray(centres), edges


def _project(points, transform):
    projected = points @ transform[:, :2].T + transform[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return projected[:, :2] / projected[:, 2:]


def _lattice(centres, seed, basis, dimensions):
    import cv2

    try:
        local = (centres - seed) @ np.linalg.inv(basis).T
    except np.linalg.LinAlgError:
        return None
    sites = [[0, 0]]
    observed = [seed]
    for offset in ((1, 1), (1, -1), (-1, 1), (-1, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):
        distances = np.linalg.norm(local - offset, axis=1)
        neighbour = distances.argmin()
        if distances[neighbour] < .63:
            sites.append(offset)
            observed.append(centres[neighbour])
    if len(sites) < 4:
        return None
    transform, _ = cv2.findHomography(np.asarray(sites, float), np.asarray(observed), 0)
    for _ in range(4):
        if transform is None or abs(np.linalg.det(transform)) < 1e-10:
            return None
        local = _project(centres, np.linalg.inv(transform))
        nearest = np.rint(np.clip(np.nan_to_num(local), -1000, 1000)).astype(int)
        errors = np.linalg.norm(_project(nearest, transform) - centres, axis=1)
        valid = ((abs(nearest).max(axis=1) < max(dimensions)) & (nearest.sum(axis=1) % 2 == 0)
                 & (abs(local - nearest).max(axis=1) < .22) & (errors < 2.))
        if valid.sum() < 12:
            return None
        sites, used = nearest[valid], centres[valid]
        if len(np.unique(sites, axis=0)) != len(sites):
            return None
        transform, _ = cv2.findHomography(sites.astype(float), used, 0)
    spans = np.ptp(sites, axis=0) + 1
    if set(spans) != set(dimensions) or transform is None:
        return None
    residual = float(np.mean((_project(sites, transform) - used) ** 2))
    return len(used), -residual, sites[:, [list(spans).index(n) for n in dimensions]], used


def _correspondences(gray, columns, rows):
    centres, edges = _centres(gray)
    fit = None
    for seed, basis in zip(centres, edges):
        guess = _lattice(centres, seed, basis, (columns, rows))
        if guess is not None and (fit is None or guess[:2] > fit[:2]):
            fit = guess
    if fit is None:
        raise ValueError("Could not recover the requested checkerboard extent from the image")
    _, _, sites, observed = fit
    sites = sites - sites.min(axis=0)
    # An even number of columns and an odd number of rows give the short edges
    # different colours at their corners. This identifies the same X axis in every photo.
    if sites[0].sum() % 2:
        sites[:, 0] = columns - 1 - sites[:, 0]
    xy = sites - (np.array([columns, rows]) - 1) / 2
    transform = homography_dlt(xy, observed)
    origin, x_axis, y_axis = _project(np.array([[0., 0.], [1., 0.], [0., 1.]]), transform)
    if np.linalg.det(np.stack([x_axis - origin, y_axis - origin])) > 0:
        xy[:, 1] *= -1
    return xy, observed


class CheckerboardCalibrator(CameraCalibrator):
    """Find a face-up board at ground_z and estimate pose in its common metric frame."""

    name = "opencv.checkerboard"
    requires = ("cv2",)
    extras = ("checkerboard",)
    summary = "Calibrate from an even-by-odd rectangular checkerboard and its square size in metres."

    def __init__(self, columns: int = 10, rows: int = 9, square_m: float | None = None):
        if type(columns) is not int or type(rows) is not int or columns < 4 or rows < 3:
            raise ValueError("Provide the number of squares across and down the board")
        if columns % 2 or rows % 2 != 1:
            raise ValueError("Use an even number of columns and an odd number of rows to fix orientation")
        if isinstance(square_m, bool) or not isinstance(square_m, (float, int)) or not np.isfinite(square_m) or square_m <= 0:
            raise ValueError("Provide the positive physical checker square side length in square_m")
        super().__init__(columns=columns, rows=rows, square_m=float(square_m))

    def calibrate(self, inputs: CalibrationInputs) -> CalibrationResult:
        import cv2

        frame = np.asarray(inputs.image)
        if frame.dtype != np.uint8 or frame.shape != (inputs.height, inputs.width, 3):
            raise ValueError("The checkerboard needs an RGB image at the calibration resolution")
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        if inputs.exclude_mask is not None:
            mask = np.asarray(inputs.exclude_mask, bool)
            if mask.shape != gray.shape:
                raise ValueError("The exclusion mask must match the checkerboard image")
            gray[mask] = 255
        xy, image = _correspondences(gray, self.params["columns"], self.params["rows"])
        site = np.rint(xy - xy.min(axis=0)).astype(int)
        train = (2 * site[:, 0] + site[:, 1]) % 5 != 0
        if (~train).sum() < 3 or train.sum() < 8:
            raise ValueError("Too few checker squares for a separate reprojection check")
        world = np.column_stack([xy * self.params["square_m"], np.full(len(xy), inputs.ground_z)])
        plane = homography_dlt(world[train, :2], image[train])
        if inputs.intrinsics is None:
            z = world[:, :2] @ plane[2, :2] + plane[2, 2]
            if np.ptp(z) < .025 * abs(np.median(z)):
                raise ValueError("Provide camera intrinsics or a tilted view of the checkerboard")
            result = calibrate_from_points(world[train], image[train], inputs.width, inputs.height,
                                           sigma_px=inputs.point_sigma_px, free_distortion=inputs.free_distortion)
        else:
            intr = inputs.intrinsics
            rotation, centre = pose_from_plane_homography(plane, intr.K(), inputs.ground_z)
            result = refine_camera(world[train], image[train], Camera(intr, rotation, centre),
                                   free=("pan", "tilt", "roll", "cx_w", "cy_w", "cz_w"),
                                   sigma_px=inputs.point_sigma_px)
        predicted, depths = result.camera.project(world[~train])
        error = np.linalg.norm(predicted - image[~train], axis=1)
        if (result.camera.centre[2] <= inputs.ground_z or np.any(depths <= 0)
                or not np.isfinite(error).all() or np.median(error) > 1.6 or np.quantile(error, .9) > 2.9):
            raise ValueError("Checkerboard calibration failed the held square reprojection check")
        result.method = self.name
        return result
