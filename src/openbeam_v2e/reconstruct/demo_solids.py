# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Fit upright chromatic blocks to independently checked silhouettes in both exterior cameras."""

import json
import re
import shutil
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import least_squares

HUES = {
    "red": (0, 12),
    "orange": (0, 19),
    "green": (31, 95),
    "blue": (92, 142),
    "yellow": (18, 38),
    "purple": (124, 165),
}
SIGNS = np.array(list(product((-0.5, 0.5), repeat=3)))
ANGLES = np.arange(32) * 2 * np.pi / 32
DIRS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def camera_frames(folder):
    import cv2

    calib = json.loads((folder / "cameras.json").read_bytes())
    stamps = json.loads((folder / "timestamps.json").read_bytes())
    begin = max(stamps[n][0] for n in ("ext1", "ext2"))
    end = min(stamps[n][-1] for n in ("ext1", "ext2"))
    if begin >= end:
        raise ValueError("no simultaneous exterior observations")
    views = []
    for name in ("ext1", "ext2"):
        info = calib[name]
        w = 800
        s = w / info["width"]
        h = round(s * info["height"])
        times = np.array(stamps[name])
        cap = cv2.VideoCapture(str(folder / (name + ".mp4")))
        frames = []
        for fraction in (0.0, 0.035, 0.95, 1.0):
            frame = int(np.argmin(np.abs(times - (begin + fraction * (end - begin)))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, img = cap.read()
            if not ok:
                cap.release()
                raise ValueError(f"missing exterior frame {name}:{frame}")
            frames.append(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA))
        cap.release()
        k = np.array([[s * info["fx"], 0, s * info["cx"]], [0, s * info["fy"], s * info["cy"]], [0, 0, 1.0]])
        views.append((frames, k @ np.linalg.inv(info["pose_camera_to_base"])[:3]))
    return views


def color_mask(im, color):
    import cv2

    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    low, high = HUES[color]
    hue = (hsv[:, :, 0] >= low) & (hsv[:, :, 0] <= high)
    if color in ("red", "orange"):
        hue |= hsv[:, :, 0] > 170
    if color in ("orange", "red"):
        b, g, r = np.moveaxis(im.astype(float), -1, 0)
        hue &= (r > 1.45 * (g + 8.0)) & (r > 1.55 * (b + 8.0))
    return hue & (hsv[:, :, 1] > (88 if color in ("red", "orange") else 66)) & (hsv[:, :, 2] > 19)


def project(x, p):
    u = x @ p[:, :3].T + p[:, 3]
    return u[:, :2] / u[:, 2:]


def pixel_candidates(frames, p, prior, color, moved):
    import cv2

    initial = color_mask(frames[0], color)
    final = color_mask(frames[-1], color) | color_mask(frames[-2], color)
    val = color_mask(frames[1], color)
    if moved:
        # An object which leaves its starting point uncovers a different surface.
        difference = np.linalg.norm(
            frames[0].astype(float) - np.median(np.stack(frames[-2:]), axis=0), axis=2
        )
        initial &= difference > 24.0
    initial = cv2.morphologyEx(initial.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), "uint8"))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(initial)
    uv = project(prior[None], p)[0]
    found = []
    for i in range(1, n):
        x, y, w, h, count = stats[i]
        if (
            count < 26
            or count > 0.016 * initial.size
            or min(w, h) < 4
            or max(w, h) > 125
            or count / (w * h) < 0.34
        ):
            continue
        yy, xx = np.where(labels[y : y + h, x : x + w] == i)
        xy = np.column_stack((xx + x, yy + y)).astype("float64")
        ctr = np.mean(xy, axis=0)
        if np.linalg.norm(ctr - uv) > 110:
            continue
        if moved and final[yy + y, xx + x].mean() > 0.67:
            continue
        keep = val[yy + y, xx + x].mean()
        if keep < 0.68:
            continue
        hull = cv2.convexHull(xy.astype("float32")).reshape(-1, 2)
        if len(hull) < 4:
            continue
        found.append((float(np.linalg.norm(ctr - uv)), ctr, hull))
    return sorted(found, key=lambda x: x[0])[:6]


def corners(params, cube):
    theta = params[-1]
    c, s = np.cos(theta), np.sin(theta)
    dims = np.repeat(params[3], 3) if cube else params[3:6]
    return (SIGNS * dims) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + params[:3]


def fit(views, prior, color, cube, moved):
    import cv2

    pools = [pixel_candidates(f, p, prior, color, moved) for f, p in views]
    best = None
    projections = [v[1] for v in views]
    for a, b in product(*pools):
        centers = [v[1] for v in (a, b)]
        h = cv2.triangulatePoints(*projections, *[v[:, None] for v in centers])[:, 0]
        if abs(h[3]) < 1e-6:
            continue
        seed = h[:3] / h[3]
        if (
            np.linalg.norm(seed - prior) > 0.20
            or max(np.linalg.norm(project(seed[None], p)[0] - v) for p, v in zip(projections, centers)) > 6
        ):
            continue
        hulls = [v[2] for v in (a, b)]
        observed = np.array([(h @ DIRS.T).max(axis=0) for h in hulls])

        def residual(q, measured):
            xyz = corners(q, cube)
            return np.array([(project(xyz, p) @ DIRS.T).max(axis=0) for p in projections]) - measured

        ndim = 1 if cube else 3
        lo = np.r_[seed - 0.11, np.full(ndim, 0.010), -np.pi]
        hi = np.r_[seed + 0.11, np.full(ndim, 0.16), np.pi]
        for yaw in (0.0, 0.55, 1.1):
            q = least_squares(
                lambda v, measured: residual(v, measured)[:, ::2].ravel(),
                np.r_[seed, np.full(ndim, 0.038), yaw],
                args=(observed,),
                bounds=(lo, hi),
                loss="soft_l1",
                f_scale=1.1,
                max_nfev=85,
            ).x
            xyz = corners(q, cube)
            holdout = np.mean(np.abs(residual(q, observed)[:, 1::2]), axis=1)
            ious = []
            for p, hull in zip(projections, hulls):
                predicted = cv2.convexHull(project(xyz, p).astype("float32"))
                agree, _ = cv2.intersectConvexConvex(predicted, hull.astype("float32"))
                union = cv2.contourArea(predicted) + cv2.contourArea(hull) - agree
                ious.append(agree / max(union, 1e-9))
            if min(ious) < 0.61 or max(holdout) > 2.25:
                continue
            sizes = np.repeat(q[3], 3) if cube else q[3:6]
            if not cube and max(sizes) / min(sizes) > 5:
                continue
            score = float(min(ious) - 0.03 * max(holdout) - 0.45 * np.linalg.norm(q[:2] - prior[:2]))
            if best is None or score > best[0]:
                best = (
                    score,
                    {
                        "center": q[:3].tolist(),
                        "size": sizes.tolist(),
                        "yaw": float(q[-1]),
                        "iou": ious,
                        "holdout_px": holdout.tolist(),
                    },
                )
    return best[1] if best else None


def registration_residual(views, prior, color, moved):
    import cv2

    pools = [pixel_candidates(f, p, prior, color, moved) for f, p in views]
    candidates = []
    projections = [p for _, p in views]
    for a, b in product(*pools):
        centers = [a[1], b[1]]
        h = cv2.triangulatePoints(*projections, *[v[:, None] for v in centers])[:, 0]
        xyz = h[:3] / h[3]
        error = np.stack([v - project(xyz[None], p)[0] for v, p in zip(centers, projections)])
        distance = np.linalg.norm(xyz - prior)
        if distance > 0.12 or np.max(np.linalg.norm(error, axis=1)) > 6:
            continue
        candidates.append((distance + np.linalg.norm(error) * 0.003, error))
    candidates.sort(key=lambda item: item[0])
    if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.025):
        return None
    return candidates[0][1]


def detect(folder, baseline):
    """Estimate geometry for explicitly named, colored box-shaped objects in the two input views."""
    import cv2

    cv2.setNumThreads(1)
    scene = ET.parse(baseline / "scene.xml")
    objects = json.loads((baseline / "objects.json").read_bytes())["objects"]
    allowed = []
    for obj in objects:
        label = obj["label"].lower()
        rid = obj["id"]
        color = next((k for k in HUES if re.search(r"\b" + k + r"\b", label)), None)
        if rid in ("moved", "target") and color and re.search(r"\b(cube|block)\b", label):
            allowed.append((rid, label, color))
    if not allowed:
        return {}
    views = camera_frames(folder)
    result = {}
    anchors = {}
    for rid, label, color in allowed:
        refbody = scene.find(f"worldbody/body[@name='{rid}']")
        if refbody is not None:
            reference = np.fromstring(refbody.get("pos"), sep=" ")
            anchor = registration_residual(views, reference, color, rid == "moved")
            if anchor is not None:
                anchors[rid] = (color, anchor)
    for rid, label, color in allowed:
        body = scene.find(f"worldbody/body[@name='{rid}']")
        if len(body.findall("geom")) != 1 or body.find("geom").get("type") not in ("box", "ellipsoid"):
            continue
        prior = np.fromstring(body.get("pos"), sep=" ")
        calibrated = views
        # A second differently colored physical object is an independent local
        # calibration reference. Correct with that object's residual only when
        # both sets of raw observations support the same small image offset.
        references = [err for key, (hue, err) in anchors.items() if key != rid and hue != color]
        if references and rid in anchors:
            correction = np.median(references, axis=0)
            if np.max(np.linalg.norm(correction - anchors[rid][1], axis=1)) < 2.5:
                calibrated = []
                for (frames, p), offset in zip(views, correction):
                    q = p.copy()
                    q[:2] += offset[:, None] * q[2]
                    calibrated.append((frames, q))
        result[rid] = fit(calibrated, prior, color, "cube" in label, rid == "moved")
        if result[rid] is not None and calibrated is not views:
            result[rid]["independent_registration_px"] = correction.tolist()
    return result


def apply(observations, baseline, output):
    """Stage a collision shape update only when its measured height is physically supported."""
    import mujoco

    valid = {k: v for k, v in observations.items() if v is not None}
    if not valid:
        return {"status": "insufficient_silhouette"}
    scene = ET.parse(baseline / "scene.xml")
    support = next(b for b in scene.findall("worldbody/body") if b.find("geom[@name='support']") is not None)
    cp = np.fromstring(support.get("pos"), sep=" ")
    half = np.fromstring(support.find("geom[@name='support']").get("size"), sep=" ")
    old_top = cp[2] + half[2]
    bottoms = {k: r["center"][2] - r["size"][2] / 2 for k, r in valid.items()}
    # Adjust the whole support plane only if two reconstructed blocks agree on
    # it. An isolated colored face cannot justify altering the table height.
    table_delta = 0.0
    if len(bottoms) >= 2 and np.ptp(list(bottoms.values())) < 0.014:
        new = float(np.median(list(bottoms.values())))
        if abs(new - old_top) < 0.090:
            table_delta = new - old_top
            cp[2] += table_delta
            support.set("pos", " ".join(f"{v:.8g}" for v in cp))
    changed = []
    for rid, r in valid.items():
        body = scene.find(f"worldbody/body[@name='{rid}']")
        geom = body.find("geom")
        prior = np.fromstring(body.get("pos"), sep=" ")
        old_half = np.fromstring(geom.get("size"), sep=" ")
        resting = prior[2] - old_half[2] + table_delta
        if abs(resting - bottoms[rid]) > 0.020:
            continue
        xyz = np.array(r["center"])
        xyz[2] = resting + r["size"][2] / 2
        body.set("pos", " ".join(f"{v:.8g}" for v in xyz))
        body.set("euler", f"0 0 {r['yaw']:.8g}")
        geom.set("type", "box")
        geom.set("size", " ".join(f"{v / 2:.8g}" for v in r["size"]))
        changed.append(rid)
    if not changed:
        return {"status": "unsupported_source_height"}
    with TemporaryDirectory(dir=output.parent) as tmp:
        candidate = Path(tmp) / "submission"
        shutil.copytree(baseline, candidate)
        ET.indent(scene)
        scene.write(candidate / "scene.xml", encoding="utf-8", xml_declaration=True)
        model = mujoco.MjModel.from_xml_path(str(candidate / "scene.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        mid = model.body("moved").id
        start = data.xpos[mid].copy()
        depth = max(
            (max(0.0, -r.dist) for r in data.contact if mid in model.geom_bodyid[[r.geom1, r.geom2]]),
            default=0.0,
        )
        for i in range(int(0.5 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        drift = float(np.linalg.norm(data.xpos[mid] - start))
        if depth > 0.002 or drift > 0.012 or not np.isfinite(data.qpos).all() or np.any(data.warning.number):
            return {"status": "unstable_passive_pose", "drift_m": drift, "initial_penetration_m": depth}
        with (candidate / "README.md").open("a", encoding="utf-8") as f:
            f.write(
                "\nChromatic block dimensions and pose were fitted to the silhouette in both calibrated exterior cameras. Training and validation use different silhouette directions. The fitted passive scene was checked under gravity.\n"
            )
        candidate.rename(output)
    return {"status": "revised", "roles": changed, "table_shift_m": table_delta, "drift_m": drift}
