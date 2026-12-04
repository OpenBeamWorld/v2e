# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Triangulate initially stationary patches which leave the pickup site and rise together."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.distance import cdist


def capture(inputs):
    import cv2

    calib = json.loads((inputs / "cameras.json").read_bytes())
    stamps = json.loads((inputs / "timestamps.json").read_bytes())
    begin = max(stamps[v][0] for v in ("ext1", "ext2"))
    end = min(stamps[v][-1] for v in ("ext1", "ext2"))
    if begin >= end:
        raise ValueError("no simultaneous exterior observations")
    times = np.linspace(begin, end, min(75, min(len(stamps[v]) for v in ("ext1", "ext2"))))
    out = []
    for view in ("ext1", "ext2"):
        info = calib[view]
        w = 512
        s = w / info["width"]
        h = round(s * info["height"])
        t = np.asarray(stamps[view])
        ids = [int(np.argmin(abs(t - now))) for now in times]
        buf = {}
        cap = cv2.VideoCapture(str(inputs / (view + ".mp4")))
        for idx in sorted(set(ids)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, im = cap.read()
            if not ok:
                cap.release()
                raise ValueError("missing registered exterior frame")
            buf[idx] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        cap.release()
        k = np.array([[s * info["fx"], 0, s * info["cx"]], [0, s * info["fy"], s * info["cy"]], [0, 0, 1.0]])
        out.append(([buf[i] for i in ids], k @ np.linalg.inv(info["pose_camera_to_base"])[:3]))
    return out


def lengths(points):
    return np.linalg.norm(points, axis=-1)


def project(x, p):
    q = x @ p[:, :3].T + p[:, 3]
    return q[..., :2] / q[..., 2:], q[..., 2]


def track_from_start(frames, p, prior, z):
    import cv2

    g = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in frames]
    box = np.array(
        [
            [prior[0] + dx, prior[1] + dy, z + dz]
            for dx in (-0.20, 0.20)
            for dy in (-0.20, 0.20)
            for dz in (-0.01, 0.24)
        ]
    )
    uv, _depth = project(box, p)
    mask = np.zeros_like(g[0])
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype("int32")), 255)
    features = cv2.goodFeaturesToTrack(g[0], 800, 0.008, 3, mask=mask, blockSize=5)
    if features is None:
        return np.empty((0, len(frames), 2))
    tracks = np.full((len(features), len(frames), 2), np.nan)
    points = features
    ids = np.arange(len(features))
    tracks[ids, 0] = points[:, 0]
    lk = {
        "winSize": (17, 17),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.012),
    }
    for i in range(1, len(frames)):
        if len(ids) == 0:
            break
        following, status, err = cv2.calcOpticalFlowPyrLK(g[i - 1], g[i], points, None, **lk)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(g[i], g[i - 1], following, None, **lk)
        good = (
            (status[:, 0] > 0)
            & (reverse[:, 0] > 0)
            & (lengths((back - points)[:, 0]) < 1.05)
            & (err[:, 0] < 21)
        )
        ids = ids[good]
        points = following[good]
        tracks[ids, i] = points[:, 0]
    initial = np.rint(tracks[:, 0]).astype(int)
    first = np.median(np.stack(frames[:3]), axis=0)
    last = np.median(np.stack(frames[-3:]), axis=0)
    changed = cv2.GaussianBlur(lengths(first - last).astype("float32"), (0, 0), 1.4)
    persistent = changed[initial[:, 1], initial[:, 0]] > 18
    delta = lengths(tracks - tracks[:, :1])
    valid = np.isfinite(delta).sum(axis=1) >= 7
    # Object points are stationary before the grasp. The arm may already
    # be moving in the first frames, and cuts off occluded tracks naturally.
    still = np.max(delta[:, :3], axis=1) < 1.7
    moving = np.nanmax(delta, axis=1) > 7
    return tracks[persistent & valid & still & moving]


def correspond(a, b, p0, p1, prior, z):
    import cv2

    if len(a) == 0 or len(b) == 0:
        return []
    ep = p1 @ np.linalg.svd(p0)[2][-1]
    cross = np.array([[0.0, -ep[2], ep[1]], [ep[2], 0.0, -ep[0]], [-ep[1], ep[0], 0.0]])
    fundamental = cross @ p1 @ np.linalg.pinv(p0)
    matches = []
    for i, t in enumerate(a):
        lines = np.column_stack([t, np.ones(len(t))]) @ fundamental.T
        lines /= np.maximum(lengths(lines[:, :2]), 1e-9)[:, None]
        errors = np.abs((b * lines[None, :, :2]).sum(axis=2) + lines[None, :, 2])
        options = np.flatnonzero(errors[:, 0] < 2.3)
        for j in options:
            ok = np.isfinite(errors[j])
            u0 = t[ok]
            u1 = b[j, ok]
            if len(u0) < 7 or np.max(lengths(u0 - u0[0])) < 6 or np.max(lengths(u1 - u1[0])) < 6:
                continue
            if np.quantile(errors[j, ok], 0.90) > 2.9:
                continue
            xyz = cv2.triangulatePoints(p0, p1, u0.T, u1.T).T
            xyz = xyz[:, :3] / xyz[:, 3:]
            start = xyz[:3].mean(axis=0)
            if not np.isfinite(xyz).all() or np.linalg.norm(start[:2] - prior[:2]) > 0.16:
                continue
            if not z - 0.012 < start[2] < z + 0.22:
                continue
            if np.any(project(xyz, p0)[1] < 0.12) or np.any(project(xyz, p1)[1] < 0.12):
                continue
            delta = xyz - start
            if np.max(delta[:, 2]) < 0.018 or np.max(lengths(delta)) < 0.03:
                continue
            if np.max(lengths(np.diff(xyz, axis=0))) > 0.14:
                continue
            move = np.argmax(lengths(delta) > 0.012)
            if move < 3:
                continue
            score = np.median(errors[j, ok]) + 0.4 * np.quantile(errors[j, ok], 0.90)
            matches.append((score, i, j, start, xyz))
    # A texture patch has one counterpart. Keep geometrically consistent
    # pairings rather than generating a cluster from repeated use of a point.
    chosen = []
    seen0 = set()
    seen1 = set()
    for row in sorted(matches, key=lambda m: m[0]):
        if row[1] in seen0 or row[2] in seen1:
            continue
        seen0.add(row[1])
        seen1.add(row[2])
        chosen.append(row)
    return chosen


def estimate(inputs, scene):
    """Report the horizontal position of a coherent tracked surface patch."""
    import cv2

    cv2.setNumThreads(1)
    root = ET.parse(scene / "scene.xml")
    moved = root.find("worldbody/body[@name='moved']")
    support = next(b for b in root.findall("worldbody/body") if b.find("geom[@name='support']") is not None)
    prior = np.fromstring(moved.get("pos"), sep=" ")
    z = (
        np.fromstring(support.get("pos"), sep=" ")[2]
        + np.fromstring(support.find("geom[@name='support']").get("size"), sep=" ")[2]
    )
    views = capture(inputs)
    tracks = [track_from_start(f, p, prior, z) for f, p in views]
    pairs = correspond(*tracks, views[0][1], views[1][1], prior, z)
    result = {
        "tracks": [len(t) for t in tracks],
        "triangulated": len(pairs),
        "prior_xy": prior[:2].tolist(),
        "tracked_patch_xy_m": None,
    }
    if len(pairs) < 3:
        return result
    pos = np.array([r[3] for r in pairs])
    posdist = cdist(pos, pos)
    groups = []
    # An object-sized neighborhood must follow nearly the same 3D transport
    # over multiple frames. This suppresses isolated shadow and gripper tracks.
    for i, r in enumerate(pairs):
        ids = []
        for j in np.flatnonzero(posdist[i] < 0.064):
            b = pairs[j][4]
            a = r[4]
            n = min(len(a), len(b))
            a = a[:n] - a[0]
            b = b[:n] - b[0]
            moving = (lengths(a) > 0.015) & (lengths(b) > 0.015)
            if moving.sum() < 3:
                continue
            if (
                np.median(lengths(a[moving] - b[moving])) < 0.015
                and np.quantile(lengths(a[moving] - b[moving]), 0.85) < 0.031
            ):
                ids.append(j)
        groups.append(ids)
    ids = max(groups, key=len)
    if len(ids) < 3:
        return result
    span = np.ptp(pos[ids], axis=0)
    center = np.median(pos[ids], axis=0)
    if np.linalg.norm(span[:2]) < 0.013 or np.linalg.norm(center[:2] - prior[:2]) > 0.105:
        return result
    result.update(tracked_patch_xy_m=center[:2].tolist(), cluster=len(ids), extent_m=span.tolist())
    return result


def apply(proposal, baseline, output):
    """Reproduce the experimental patch-as-center candidate after a passive gravity check."""
    import mujoco

    if proposal["tracked_patch_xy_m"] is None:
        return {"status": "insufficient_motion_evidence"}
    original = ET.parse(baseline / "scene.xml")
    body = original.find("worldbody/body[@name='moved']")
    prior = np.fromstring(body.get("pos"), sep=" ")
    if not np.allclose(prior[:2], proposal["prior_xy"]):
        raise ValueError("source pose mismatch")
    candidate = prior.copy()
    candidate[:2] = proposal["tracked_patch_xy_m"]
    delta = float(np.linalg.norm(candidate[:2] - prior[:2]))
    if delta <= 0.003:
        return {"status": "within_tracking_resolution", "delta_m": delta}
    with TemporaryDirectory(dir=output.parent) as scratch:
        trial = Path(scratch) / "submission"
        shutil.copytree(baseline, trial)
        body.set("pos", " ".join(f"{v:.8g}" for v in candidate))
        ET.indent(original)
        original.write(trial / "scene.xml", encoding="utf-8", xml_declaration=True)
        model = mujoco.MjModel.from_xml_path(str(trial / "scene.xml"))
        data = mujoco.MjData(model)
        mid = model.body("moved").id
        mujoco.mj_forward(model, data)
        penetration = max(
            (
                max(0.0, -float(row.dist))
                for row in data.contact
                if mid in model.geom_bodyid[[row.geom1, row.geom2]]
            ),
            default=0.0,
        )
        if penetration > 0.002:
            return {"status": "passive_geometry_overlap", "penetration_m": penetration, "delta_m": delta}
        drift = 0.0
        for _ in range(int(np.ceil(0.45 / model.opt.timestep))):
            mujoco.mj_step(model, data)
            drift = max(drift, float(np.linalg.norm(data.xpos[mid, :2] - candidate[:2])))
        drop = float(candidate[2] - data.xpos[mid, 2])
        if (
            not np.isfinite(data.qpos).all()
            or np.any(data.warning.number)
            or drift > 0.010
            or abs(drop) > 0.012
        ):
            return {"status": "unsupported_passive_pose", "drift_m": drift, "drop_m": drop, "delta_m": delta}
        with (trial / "README.md").open("a", encoding="utf-8") as stream:
            stream.write(
                f"\nThe moved body's starting horizontal position was fitted to {proposal['cluster']} distinct stereo motion tracks leaving the pickup site together. Its passive rest position was simulated for 0.45 s.\n"
            )
        trial.rename(output)
        return {"status": "revised", "drift_m": drift, "delta_m": delta, "initial_penetration_m": penetration}
