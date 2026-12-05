# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Measure a stationary, horizontal circular rim from calibrated image extrema."""
from __future__ import annotations

from numbers import Real

import numpy as np

from .round_vessel import _vector, _wall_thickness
from .support_polygon import _projection


def _outline(values):
    if np.shape(values) != (4,) or any(
        x is not None and (isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x))
        for x in values
    ):
        raise ValueError("Supply four finite pixel coordinates or None for an unseen extremum")
    v = np.asarray(values, dtype=float)
    if np.any(v[:2] >= v[2:]):
        raise ValueError("Outer rim extrema must be in left, top, right, bottom order")
    return v


def _fit(projections, outlines):
    # Pixel u defines a plane through the camera. At a horizontal circle's
    # extremum, n.center + offset +/- radius * ||n.xy|| = 0. The sign
    # distinguishes a true tangency on the left/top from the right/bottom.
    rows, offsets, depths = [], [], []
    for p, outline in zip(projections, outlines):
        for i in np.flatnonzero(np.isfinite(outline)):
            plane = p[i % 2] - outline[i] * p[2]
            sign = -1 if i < 2 else 1
            rows.append([*plane[:3], sign * np.linalg.norm(plane[:2])])
            offsets.append(-plane[3])
            depths.append(p[2])
    a, b = np.array(rows), np.array(offsets)
    q, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank < 4 or q[3] <= 0:
        return None
    # Approximate pixel residuals by dividing plane errors by viewing depth.
    depth = np.array(depths) @ np.r_[q[:3], 1.]
    if depth.min() <= 0:
        return None
    q, _, rank, s = np.linalg.lstsq(a / depth[:, None], b / depth, rcond=None)
    if rank < 4 or q[3] <= 0:
        return None
    return q, float(1 / s[-1])


def _extrema(p, q):
    # Squaring the tangent equation gives a quadratic in each pixel
    # coordinate. Solve relative to the projected centre for precision.
    c = p @ np.r_[q[:3], 1.]
    w = p[2, :2] * q[3]
    if c[2] <= np.linalg.norm(w):
        return None
    centre = c[:2] / c[2]
    n = p[:2, :2] * q[3] - centre[:, None] * w
    a = c[2]**2 - w @ w
    b = n @ w
    span = np.sqrt(b**2 + a * np.sum(n**2, axis=1)) / a
    return np.r_[centre - b/a - span, centre - b/a + span]


def measure_rim_extrema(views, *, support_z_m, base_radius_m):
    """Independently fit two stereo pairs. Only accepted fits include shell geometry.

    Per view supply id, projection, frame_id, held_frame_id, extrema_px and
    held_extrema_px. Coordinates are left, top, right, bottom of the *outer*
    rim, with None at clipped or occluded extrema. World Z is vertical.
    """
    if any(isinstance(x, bool) or not isinstance(x, Real) for x in (support_z_m, base_radius_m)):
        raise ValueError("Supply numeric support height and base radius priors in metres")
    support, base = _vector([support_z_m, base_radius_m], 2, "Support height and base radius")
    if base <= 0:
        raise ValueError("A positive base radius prior is required")
    if (len(views) != 2 or any(not isinstance(v["id"], str) or not v["id"].strip() for v in views)
            or views[0]["id"] == views[1]["id"]):
        raise ValueError("Two distinct calibrated cameras are required")
    frames = {v["id"]: [v["frame_id"], v["held_frame_id"]] for v in views}
    for pair in frames.values():
        if any(type(i) is not int or i < 0 for i in pair) or pair[0] == pair[1]:
            raise ValueError("Each camera needs distinct nonnegative frame indices")
    projections = [_projection(v) for v in views]
    projections = [p / np.linalg.norm(p[2, :3]) for p in projections]
    eyes = np.array([-np.linalg.solve(p[:, :3], p[:, 3]) for p in projections])
    if np.linalg.norm(eyes[0] - eyes[1]) < .0001:
        raise ValueError("The cameras must have a measurable stereo baseline")

    obs = np.array([[_outline(v[key]) for v in views] for key in ("extrema_px", "held_extrema_px")])
    counts = np.isfinite(obs).sum(axis=2)
    evidence = {"visible_extrema": counts.tolist()}
    priors = dict(support_z_m=float(support), base_radius_m=float(base))
    result = dict(accepted=False, frames=frames, priors=priors, evidence=evidence)
    if counts.min() < 3:
        evidence["reason"] = "Need three visible extrema per camera at each time"
        return result
    fits, predictions, angles, elevations, sensitivity = [], [], [], [], []
    for outline in obs:
        fit = _fit(projections, outline)
        if fit is None:
            evidence["reason"] = "No unique positive-radius fit in front of both cameras"
            return result
        q, amplification = fit
        uv = [_extrema(p, q) for p in projections]
        if any(u is None for u in uv) or np.any(eyes[:, 2] <= q[2]):
            evidence["reason"] = "Both cameras must see the opening from above and in front"
            return result
        rays = eyes - q[:3]
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        elevations.append(float(np.rad2deg(np.arcsin(np.min(rays[:, 2])))))
        angles.append(float(np.rad2deg(np.arccos(min(abs(rays[0] @ rays[1]), 1.)))))
        sensitivity.append(amplification)
        predictions.append(np.array(uv))
        fits.append(q)
    primary, held = fits
    train_error = float(np.nanmax(abs(predictions[0] - obs[0])))
    held_error = float(np.nanmax(abs(predictions[0] - obs[1])))
    independent_error = float(np.nanmax(abs(predictions[1] - obs[1])))
    delta = float(np.linalg.norm(primary[:3] - held[:3]) + abs(primary[3] - held[3]))
    tolerance = min(.008, .12 * min(q[3] for q in fits))
    checks = dict(
        parallax=min(angles) >= 3.,
        visible_opening=min(elevations) >= 10.,
        resolved=all(np.min(uv[:, 2:] - uv[:, :2]) >= 16. for uv in predictions),
        conditioned=bool(max(sensitivity) <= tolerance),
        reprojection=max(train_error, held_error, independent_error) <= 4.,
        repeated_rim=bool(delta <= tolerance),
        open_shell=all(min(q[2] - support, q[3], base) > _wall_thickness(base, q[3]) for q in fits),
    )
    evidence.update(checks=checks, training_max_px=train_error, held_max_px=held_error,
                    independent_max_px=independent_error, rim_disagreement_m=delta,
                    minimum_parallax_deg=min(angles), minimum_elevation_deg=min(elevations),
                    approximate_sensitivity_m_per_px=max(sensitivity),
                    fits_center_xyz_radius_m=[q.tolist() for q in fits])
    if all(checks.values()):
        result.update(accepted=True, geometry=dict(
            center_xy_m=primary[:2].tolist(), rim_radius_m=float(primary[3]),
            height_m=float(primary[2] - support), **priors))
    return result
