# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Recover a finite capsule from paired image strips and calibrated camera rays."""

import re

import numpy as np


def colors(text):
    return re.findall(
        r"\b(red|orange|yellow|green|cyan|teal|blue|purple|pink|brown|black|white|gray|grey|silver)\b",
        text.split(" with ")[0],
    )


def color_support(im, words):
    import cv2

    if not words:
        return np.ones(im.shape[:2], np.float32)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype("float32")
    h, s, v = hsv[:, :, 0], hsv[:, :, 1] / 255.0, hsv[:, :, 2] / 255.0
    tag = {
        "red": 0,
        "orange": 12,
        "yellow": 29,
        "green": 61,
        "cyan": 88,
        "teal": 85,
        "blue": 111,
        "purple": 139,
        "pink": 165,
        "brown": 11,
    }
    scores = []
    for word in words:
        if word in tag:
            a = np.abs(h - tag[word])
            a = np.minimum(a, 180 - a)
            prior = np.exp(-0.5 * (a / (15 if word in ("pink", "brown") else 12)) ** 2) * np.minimum(
                1, s / 0.42
            )
            if word == "brown":
                prior *= np.clip((0.97 - v) / 0.38, 0, 1)
        elif word == "black":
            prior = np.clip((0.55 - v) / 0.38, 0, 1)
        elif word == "white":
            prior = np.clip((v - 0.48) / 0.41, 0, 1) * np.clip((0.48 - s) / 0.37, 0, 1)
        else:
            prior = np.clip((0.46 - s) / 0.36, 0, 1) * np.clip((v - 0.12) / 0.34, 0, 1)
        scores.append(prior)
    return 0.12 + 0.88 * np.maximum.reduce(scores)


def visible_line(pixels):
    uv = np.asarray(pixels, dtype=float)
    if len(uv) < 15:
        return None
    centre = uv.mean(axis=0)
    radii, vecs = np.linalg.eigh(np.cov((uv - centre).T))
    if radii[0] < 0 or radii[1] < 5 or radii[1] < 4.5 * max(0.5, radii[0]):
        return None
    axis = vecs[:, -1]
    lateral = vecs[:, 0]
    u = (uv - centre) @ axis
    lo, hi = np.quantile(u, [0.012, 0.988])
    if hi - lo < 9:
        return None
    return centre, axis, np.array([lo, hi]), float(np.quantile(abs((uv - centre) @ lateral), 0.90))


def intersect(cameras, supports, seed, table_z):
    """Intersect two backprojected lines and recover their shared finite interval and radius."""
    lines = [visible_line(uv) for uv in supports]
    if any(line is None for line in lines):
        return None
    normals = []
    for cam, (c, u, ends, half_width) in zip(cameras, lines):
        rays = cam.rays(c + ends[:, None] * u)
        n = np.cross(*rays)
        n /= np.linalg.norm(n)
        normals.append(n)
    direction = np.cross(*normals)
    strength = np.linalg.norm(direction)
    if strength < 0.18:
        return None
    direction /= strength
    planes = np.array(normals)
    seed = np.asarray(seed, float)
    b = np.array([np.dot(n, cam.centre - seed) for n, cam in zip(normals, cameras)])
    origin = seed + np.linalg.lstsq(planes, b, rcond=None)[0]
    intervals = []
    radii = []
    for cam, (centre, axis, ends, width) in zip(cameras, lines):
        end_rays = cam.rays(centre + ends[:, None] * axis)
        bounds = []
        for ray in end_rays:
            # Solve the two closest positive ray/axis parameters in metres.
            t, s = np.linalg.lstsq(np.column_stack((direction, -ray)), cam.centre - origin, rcond=None)[0]
            if s <= 0:
                return None
            bounds.append(t)
        intervals.append(sorted(bounds))
        mid = origin + np.mean(bounds) * direction
        pix, depth = cam.project(mid[None, :])
        if depth[0] < 0.05:
            return None
        edge = cam.rays(pix + np.array([-axis[1], axis[0]]) * width)[0]
        radii.append(float(np.linalg.norm(np.cross(mid - cam.centre, edge))))
    lo = max(p[0] for p in intervals)
    hi = min(p[1] for p in intervals)
    if hi - lo < 0.035 or hi - lo > 0.34:
        return None
    union = max(p[1] for p in intervals) - min(p[0] for p in intervals)
    if (hi - lo) < 0.64 * union:
        return None
    centre = origin + 0.5 * (lo + hi) * direction
    radius = float(np.median(radii))
    length = hi - lo
    if radius <= 0.001 or radius > 0.023 or length < 4 * radius or np.linalg.norm(centre - seed) > 0.070:
        return None
    # Physical radius shifts a sloped rod's lowest contact point, even at zero tilt.
    if centre[2] - 0.5 * max(0, length - 2 * radius) * abs(direction[2]) - radius < table_z - 0.014:
        return None
    if direction[2] < 0:
        direction = -direction
    return {
        "centre": centre.tolist(),
        "axis_xyz": direction.tolist(),
        "length_m": float(length),
        "radius_m": radius,
        "common_interval_fraction": float(length / union),
        "plane_sine": float(strength),
    }


def sample(im, pts):
    xy = np.rint(pts).astype(int)
    return im[np.clip(xy[:, 1], 0, im.shape[0] - 1), np.clip(xy[:, 0], 0, im.shape[1] - 1)]


def strip(c, u, lo, hi, width):
    n = np.array([-u[1], u[0]])
    a = np.linspace(lo, hi, max(12, int(hi - lo) + 1))
    w = np.linspace(-width, width, max(3, int(2 * width) + 1))
    aa, ww = np.meshgrid(a, w)
    return np.unique(np.rint(c + aa.reshape(-1, 1) * u + ww.reshape(-1, 1) * n).astype(int), axis=0)


def regions(view, phase, phrase):
    """Find finite, elongated motion regions and opposing edge pairs in one image."""
    import cv2

    im = view[phase]
    change = view["change"]
    sal = view["sal_start" if phase == "initial" else "sal_end"]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(float)
    pri = color_support(im, colors(phrase))
    words = bool(colors(phrase))
    output = []
    hh, ww = change.shape

    def add(uv, kind):
        if len(uv) < 16 or len(uv) > 4000:
            return
        ln = visible_line(uv)
        if ln is None:
            return
        c, u, ends, w = ln
        L = ends[1] - ends[0]
        if not 9 <= L <= 155 or not 0.8 <= w <= 14 or L / (2 * w) < 2.15:
            return
        n = np.array([-u[1], u[0]])
        mid = c + np.mean(ends) * u
        t = (uv - c) @ u
        centers = np.linspace(*ends, 9)[1:-1]
        profile = np.array(
            [
                np.median(sample(lab, uv[abs(t - pos) < max(1.2, L / 10)]), axis=0)
                if (abs(t - pos) < max(1.2, L / 10)).any()
                else sample(lab, (c + pos * u)[None, :])[0]
                for pos in centers
            ]
        )
        middle = c + np.linspace(*ends, 13)[:, None] * u
        outside = np.array([sample(lab, middle + sgn * (w + 2) * n) for sgn in (-1, 1)])
        contrast = float(np.mean(np.linalg.norm(outside - sample(lab, middle)[None, :, :], axis=2)))
        movement = float(np.mean(sample(change, uv)))
        named = float(np.quantile(sample(pri, uv), 0.72))
        if movement < 0.14 or contrast < 8 or (words and named < 0.43):
            return
        clean = L / (2 * w)
        support = np.clip(contrast / 36, 0.15, 1)
        score = (
            (0.30 + 0.70 * min(1, movement))
            * (0.35 + 0.65 * support)
            * (0.45 + 0.55 * named)
            * (0.52 + 0.48 * min(1, clean / 5))
        )
        output.append(
            {
                "c": mid.copy(),
                "u": u.copy(),
                "L": L,
                "w": w,
                "profile": profile,
                "uv": uv,
                "score": float(score),
                "motion": movement,
                "contrast": contrast,
                "color": named,
                "kind": kind,
            }
        )

    def components(mask):
        count, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
        for k in range(1, count):
            x, y, w, h, area = stats[k]
            if 18 <= area <= 2500 and 9 <= max(w, h) <= 165:
                yy, xx = np.where(ids[y : y + h, x : x + w] == k)
                add(np.column_stack((xx + x, yy + y)), "connected")

    for threshold in (0.2, 0.53):
        mask = change > threshold
        components(mask & (sal > 0.18))
        components(mask & (sal > 0.38))
        if words:
            components(mask & (pri > 0.47))
    chrom = (hsv[:, :, 1] > 53) & (change > 0.2)
    for hue in range(0, 180, 30):
        delta = abs(hsv[:, :, 0].astype(int) - hue)
        components(chrom & (np.minimum(delta, 180 - delta) < 19))
    components((change > 0.22) & (hsv[:, :, 1] < 64) & (hsv[:, :, 2] > 145))
    components((change > 0.22) & (hsv[:, :, 2] < 90))
    # Opposing parallel image edges can delimit one tool even if the hand joins
    # the change component or the cap and body have different colours.
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))[
        0
    ]
    lines = []
    for line in [] if segments is None else np.asarray(segments).reshape(-1, 4):
        a, b = line[:2], line[2:]
        length = np.linalg.norm(b - a)
        if length < 10 or length > 155:
            continue
        u = (b - a) / length
        if u[0] < 0:
            u = -u
        c = (a + b) / 2
        strength = float(
            np.mean(sample(change, c + u * np.linspace(-0.39 * length, 0.39 * length, 7)[:, None]))
        )
        if strength > 0.11:
            lines.append((strength * min(length, 65), c, u, length))
    lines = sorted(lines, key=lambda e: -e[0])[:130]
    for i, (_, c, u, L) in enumerate(lines):
        n = np.array([-u[1], u[0]])
        for _, c2, v, L2 in lines[i + 1 :]:
            if abs(u @ v) < 0.975:
                continue
            delta = c2 - c
            offset = delta @ n
            width = abs(offset) / 2
            if not 1.15 <= width <= 13:
                continue
            a = delta @ u
            lo = max(-L / 2, a - L2 / 2)
            hi = min(L / 2, a + L2 / 2)
            if hi - lo < max(9, 0.59 * min(L, L2), 4.5 * width):
                continue
            uv = strip(c + offset * n / 2, u, lo, hi, width)
            if (
                (uv[:, 0] < 1).any()
                or (uv[:, 1] < 1).any()
                or (uv[:, 0] >= ww - 1).any()
                or (uv[:, 1] >= hh - 1).any()
            ):
                continue
            add(uv, "paired_edges")
    ranked = []
    for row in sorted(output, key=lambda p: -p["score"]):
        if any(
            np.linalg.norm(row["c"] - q["c"]) < 4.5
            and abs(row["u"] @ q["u"]) > 0.88
            and min(row["L"], q["L"]) > 0.58 * max(row["L"], q["L"])
            for q in ranked
        ):
            continue
        ranked.append(row)
        if len(ranked) == 42:
            break
    return ranked


def fit(views, phase, phrase, z_table):
    """Rank geometrically consistent stereo strips, abstaining on spatial ambiguity."""
    props = [regions(v, phase, phrase) for v in views]
    cams = [v["cam"] for v in views]
    report = {
        "phase": phase,
        "candidates_per_view": [len(q) for q in props],
        "stereo_pairs": 0,
        "finite_rods": 0,
        "ranked": [],
    }
    report["image_proposals"] = [
        [
            {
                "centre_px": q["c"].tolist(),
                "axis_xy": q["u"].tolist(),
                "length_px": float(q["L"]),
                "half_width_px": float(q["w"]),
                "image_score": q["score"],
                "method": q["kind"],
            }
            for q in view
        ]
        for view in props
    ]
    if min(report["candidates_per_view"]) == 0:
        report["decision"] = "no image candidates"
        return None, report
    for candidates, cam in zip(props, cams):
        for p in candidates:
            p["ray"] = cam.rays(p["c"][None, :])[0]
    options = []
    for a in props[0]:
        for b in props[1]:
            x, y = a["ray"], b["ray"]
            cos = float(x @ y)
            den = 1 - cos * cos
            if den < 0.035:
                continue
            v = cams[1].centre - cams[0].centre
            t = (v @ x - cos * (v @ y)) / den
            s = cos * t - v @ y
            if min(t, s) < 0.06:
                continue
            p0, p1 = cams[0].centre + t * x, cams[1].centre + s * y
            gap = np.linalg.norm(p1 - p0)
            seed = (p0 + p1) / 2
            if gap > 0.025 or not (
                0.07 < seed[0] < 0.94
                and abs(seed[1]) < 0.64
                and np.hypot(*seed[:2]) < 1
                and z_table - 0.012 < seed[2] < z_table + 0.29
            ):
                continue
            report["stereo_pairs"] += 1
            model = intersect(cams, [a["uv"], b["uv"]], seed, z_table)
            if model is None:
                continue
            pa, pb = a["profile"], b["profile"]
            weights = np.array([0.55, 1.0, 1.0])
            distance = min(
                float(np.mean(np.linalg.norm((pa - profile) * weights, axis=1))) for profile in (pb, pb[::-1])
            )
            if distance > 36:
                continue
            shape = model["common_interval_fraction"]
            axis = np.array(model["axis_xyz"])
            bottom = (
                model["centre"][2]
                - (model["length_m"] / 2 - model["radius_m"]) * abs(axis[2])
                - model["radius_m"]
            )
            strength = (
                np.sqrt(a["score"] * b["score"])
                * shape
                * np.exp(-0.5 * (gap / 0.011) ** 2 - 0.5 * (distance / 25) ** 2)
                * np.exp(-0.5 * (max(0, bottom - z_table - 0.06) / 0.13) ** 2)
            )
            options.append(
                (
                    float(strength),
                    model,
                    {
                        "pixels": [p["c"].tolist() for p in (a, b)],
                        "types": [p["kind"] for p in (a, b)],
                        "colour_distance": distance,
                        "ray_gap_m": float(gap),
                        "motion": [a["motion"], b["motion"]],
                    },
                )
            )
    report["finite_rods"] = len(options)
    distinct = []
    for score, model, e in sorted(options, key=lambda q: -q[0]):
        if any(
            np.linalg.norm(np.array(model["centre"]) - r["model"]["centre"]) < 0.032
            and abs(np.dot(model["axis_xyz"], r["model"]["axis_xyz"])) > 0.80
            for r in distinct
        ):
            continue
        distinct.append({"score": score, "model": model, "geometry": e})
        if len(distinct) == 8:
            break
    report["ranked"] = distinct
    if not distinct:
        report["decision"] = "no shared finite rod"
        return None, report
    if distinct[0]["score"] < 0.25:
        report["decision"] = "weak cross-view evidence"
        return None, report
    if len(distinct) > 1 and distinct[0]["score"] < 1.15 * distinct[1]["score"]:
        report["decision"] = "spatial ambiguity"
        return None, report
    report["decision"] = "supported"
    return distinct[0]["model"], report
