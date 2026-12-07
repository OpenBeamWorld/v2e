# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Follow a demo's moved object and target through both exterior videos, and read the handling off the tracks.

A RoboSimReady demo input holds two calibrated exterior videos of a robot moving one object. This
module tracks that object and its target through evenly spaced frames of both videos and derives,
from the tracks and the calibration alone, where the object starts, how it is carried and where it
is let go. Install the `demo-workspace`, `perception` and `sam2` extras and run:

    python -m openbeam_v2e.reconstruct.demo_tracks INPUT BASELINE OUTPUT

INPUT is a RoboSimReady demo input directory (`cameras.json`, `ext1.mp4`, `ext2.mp4`, optionally
`timestamps.json`). BASELINE is a submission whose `objects.json` labels `moved` and `target` and
whose `scene.xml` gives the height of the work surface. OUTPUT is a new folder; it receives
`demo-tracks.json` (`v2e.demo-tracks/1`) and `demo-masks.npz` (first-frame masks keyed `VIEW/ROLE`,
the archive `demo_placement` and `demo_handling` read).

Which object. A detector's best box for a name is often another object of that name. In each view
the best-scoring boxes for the moved object's label and for a few general names become candidates,
and the video segmenter follows all of them. A candidate is a mover when it stays put at first
(the robot does not) and later travels at least `MOVES_SIZES` of its own size. The moved object is
the pair of movers, one per view, whose start rays pass closest and that move at the same time.
Where only one view has a mover, its ray is cut with the work surface and a box around that point
prompts the segmenter in the other view. Where no candidate moves, the best box of the label is
kept and the record says so.

What the tracks give (all in the base frame, metres):

- `triangulated`: per kept frame, the midpoint of the closest approach of the two rays through the
  mask centres, and how far apart the rays pass.
- `rest_points`: where the object starts (median of the first still frames) and where it ends.
- `carried_path`: while the gripper holds the object the two move together, so the object's track
  is the gripper's path up to a constant offset: the rise and sideways travel from the grasp to the
  release, and whether the object is set down or let fall.
- `rod_axis`: a rod's axis from its first-frame masks. Each view's long mask axis spans a plane
  with the camera centre; the two planes meet in the axis.

A mask centre is the centre of an outline. It moves when the gripper hides part of the object and
when the object turns in the grip, so a carried path is good to a few centimetres, not millimetres.
Every threshold is a module constant. They were chosen on the public RoboSimReady demos, so results
on those demos do not validate them independently.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from openbeam_v2e.reconstruct.demo_placement import (
    DETECTOR,
    SEGMENTER,
    VIEWS,
    clean_label,
    closest_approach,
    pixel_ray,
    read_cameras,
)

SCHEMA = "v2e.demo-tracks/1"
TRACKS_FILE, MASKS_FILE = "demo-tracks.json", "demo-masks.npz"
ROLES = ("moved", "target")
GENERAL_NAMES = ("pen", "marker", "small object", "tool", "toy")  # asked for beside the moved object's own label

FRAMES = 150  # at most this many evenly spaced frames of each video are followed
CANDIDATES = 6  # boxes followed per view as possible moved objects
CANDIDATE_MIN_SCORE = 0.02
CANDIDATE_OVERLAP_MAX = 0.4  # boxes overlapping more than this (intersection over union) are one candidate
CANDIDATE_AREA_MAX = 0.08  # a box covering more of the picture than this is not a hand-sized object
MOVES_SIZES = 1.5  # an object has moved when its mask centre is this many mask sizes from its start
STILL_SHARE, STILL_SIZES = 0.10, 0.35  # over the first tenth of the video a mover stays within this of its start
SEEN_SHARE = 0.5  # a candidate needs a mask in this share of the frames
PAIR_GAP_MAX_M = 0.04  # the start rays of a pair of movers pass this close
PAIR_TOGETHER_MIN = 0.4  # correlation of "has moved" between the two views of a pair
OTHER_VIEW_BOX_PX = 40  # half side of the box that prompts the other view around the expected place
ABOVE_SURFACE_M = 0.010  # the mask centre of a small object lying on the surface is about this far above it

RAY_GAP_M = 0.025  # rays through one object's centres pass this close for a rest point to count
EDGE_FRAMES = 6
STILL_PX = 6.0
CARRY_GAP_M = 0.06  # a looser limit for the carried path: the centres of a held object need not be one point
LIFT_M, LIFT_AHEAD = 0.012, 5  # the object has left its level when it is this much higher and still higher five frames on
FALL_MPS = 0.28  # a fall, not a lowering: the height drops at least this fast between two kept frames
ABOVE_REST_M = 0.015  # the object is not yet at rest while it is this much higher than where it ends
DRIFT_M = 0.025  # once at rest the track may not leave the resting height by more than this
REST_FRAMES = 4
ROD_ELONGATED = 2.2  # a rod's mask is at least this many times longer than wide in a view
ROD_MEET_DEG = 12.0  # the two views' planes through the rod meet at least at this angle


# ---------------------------------------------------------------- which candidate moves


def travel(series: Sequence[Mapping[str, Any] | None]):
    """A track's distance from its start per frame in mask sizes (NaN where unseen), its start pixel and size; or None."""
    seen = [entry for entry in series if entry]
    if len(seen) < max(8, SEEN_SHARE * len(series)):
        return None
    first = np.median([entry["centre"] for entry in seen[:5]], axis=0)
    size = max(float(np.sqrt(np.median([entry["area"] for entry in seen[:5]]))), 1.0)
    distance = np.array([np.hypot(*(np.asarray(entry["centre"]) - first)) / size if entry else np.nan for entry in series])
    return distance, first, size


def seen_to_move(series: Sequence[Mapping[str, Any] | None]) -> float:
    """The farthest a track gets from its start, in mask sizes; 0 for a track seen in too few frames."""
    found = travel(series)
    return 0.0 if found is None else float(np.nanmax(found[0]))


def mover(series: Sequence[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """The track's motion when it stays put at first and then moves away, else None."""
    found = travel(series)
    if found is None:
        return None
    distance, first, size = found
    early = distance[: max(4, int(STILL_SHARE * len(distance)))]
    if np.nanmax(distance) < MOVES_SIZES or not (np.all(np.isnan(early)) or np.nanmax(early) <= STILL_SIZES):
        return None
    return {"travel": distance, "first": first, "size": size, "peak": float(np.nanmax(distance))}


def moving_together(first: np.ndarray, second: np.ndarray) -> float:
    """Correlation over the frames both tracks are seen of "has moved away from its start"; 0 when undefined."""
    count = min(len(first), len(second))
    a, b = first[:count], second[:count]
    both = ~np.isnan(a) & ~np.isnan(b)
    away_a, away_b = a[both] > MOVES_SIZES / 2, b[both] > MOVES_SIZES / 2
    if both.sum() < 10 or away_a.std() == 0 or away_b.std() == 0:
        return 0.0
    return float(np.corrcoef(away_a, away_b)[0, 1])


def pick_moved(candidates: Mapping[str, Mapping[str, Sequence]], cameras: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The pair of movers, one per view, that starts at one place and moves at one time.

    `candidates` maps each view to its candidate tracks by name. Returns `pair` (the two names, or
    None), the movers found per view and, for a pair, its start point, ray gap and correlation.
    """
    found = {view: {name: motion for name, series in candidates.get(view, {}).items() if (motion := mover(series))} for view in VIEWS}
    best = None
    for name_a, a in found[VIEWS[0]].items():
        for name_b, b in found[VIEWS[1]].items():
            met = closest_approach(*pixel_ray(cameras[VIEWS[0]], a["first"]), *pixel_ray(cameras[VIEWS[1]], b["first"]))
            together = moving_together(a["travel"], b["travel"])
            if met is not None and met[1] < PAIR_GAP_MAX_M and together >= PAIR_TOGETHER_MIN and (best is None or met[1] < best["ray_gap_m"]):
                best = {"pair": [name_a, name_b], "start_m": met[0].tolist(), "ray_gap_m": met[1], "together": together}
    record = {"movers": {view: {name: round(motion["peak"], 2) for name, motion in found[view].items()} for view in VIEWS}}
    return {"pair": None, **record, **(best or {})}


def other_view_box(cameras, view: str, pixel, surface_height_m: float, other: str) -> list[float] | None:
    """The box in the other view around the place where a view's ray meets the work surface, or None."""
    origin, direction = pixel_ray(cameras[view], pixel)
    if abs(direction[2]) < 0.15:  # the view looks along the surface
        return None
    point = origin + direction * ((surface_height_m + ABOVE_SURFACE_M - origin[2]) / direction[2])
    pose = cameras[other]["pose"]
    local = (point - pose[:3, 3]) @ pose[:3, :3]
    if local[2] <= 0.05:
        return None
    x = cameras[other]["fx"] * local[0] / local[2] + cameras[other]["cx"]
    y = cameras[other]["fy"] * local[1] / local[2] + cameras[other]["cy"]
    width, height = cameras[other]["size"]
    if not (0 <= x < width and 0 <= y < height):
        return None
    return [x - OTHER_VIEW_BOX_PX, y - OTHER_VIEW_BOX_PX, x + OTHER_VIEW_BOX_PX, y + OTHER_VIEW_BOX_PX]


# ---------------------------------------------------------------- what the tracks give


def triangulated(tracks: Mapping[str, Any], cameras: Mapping[str, Mapping[str, Any]], role: str) -> dict[str, Any] | None:
    """Per kept frame with a mask in both views: the two-view point of one object, the ray gap, the pixels and areas."""
    views = tracks.get("views", {})
    if any(view not in views or role not in views[view].get("tracks", {}) for view in VIEWS):
        return None
    first, second = (views[view]["tracks"][role] for view in VIEWS)
    count = min(len(first), len(second))
    rows = []
    for i in range(count):
        j = i if len(first) == len(second) else round(i * (len(second) - 1) / max(1, len(first) - 1))
        a, b = first[i], second[j]
        if not a or not b or not a.get("area") or not b.get("area"):
            continue
        met = closest_approach(*pixel_ray(cameras[VIEWS[0]], a["centre"]), *pixel_ray(cameras[VIEWS[1]], b["centre"]))
        if met is None:
            continue
        rows.append({"i": i, "point": met[0], "gap": met[1], "px": (a["centre"], b["centre"]), "area": (a["area"], b["area"])})
    return {"rows": rows, "frames": count}


def rest_points(rows: Sequence[Mapping[str, Any]], frames: int) -> dict[str, Any] | None:
    """Where a track starts and, when it is seen to the end, where it ends; None when the rays never meet."""
    good = [row for row in rows if row["gap"] < RAY_GAP_M]
    if not good:
        return None
    first = good[0]
    still = [
        row
        for row in good
        if row["i"] <= first["i"] + 3 * EDGE_FRAMES and all(np.hypot(*np.subtract(row["px"][k], first["px"][k])) < STILL_PX for k in (0, 1))
    ][:EDGE_FRAMES]
    last = [row for row in good if row["i"] >= frames - 1 - 2 * EDGE_FRAMES][-EDGE_FRAMES:]
    found: dict[str, Any] = {"start": np.median([row["point"] for row in still], axis=0), "start_frames": len(still), "good_frames": len(good)}
    if last:
        end = np.median([row["point"] for row in last], axis=0)
        found.update(
            end=end,
            end_frames=len(last),
            end_spread_m=float(np.max(np.linalg.norm(np.array([row["point"] for row in last]) - end, axis=1))),
            end_area_ratio=[float(np.median([row["area"][k] for row in last]) / max(1.0, np.median([row["area"][k] for row in still]))) for k in (0, 1)],
            travel_m=float(np.linalg.norm(end - found["start"])),
        )
    return found


def carried_path(rows: Sequence[Mapping[str, Any]], frames: int, times: Sequence[float]) -> dict[str, Any]:
    """The gripper's path from grasp to release, read off the carried object's track.

    `times` are the seconds of the kept frames. Returns `status` "carried" with the grasp point
    (the object just before it leaves its level), the release point (the last frame it is still
    carried: where its final descent turns into a fall, or the first frame within 15 mm of its
    resting height when it is set down), `rise_m`, `travel_m` (sideways) and `drop_m`; otherwise
    the reason there is no path.
    """
    good = [row for row in rows if row["gap"] < CARRY_GAP_M]
    if len(good) < 12:
        return {"status": "too few frames where both views hold the object"}
    index = np.array([row["i"] for row in good])
    stamp = np.array([times[i] for i in index], dtype=float)
    points = np.array([row["point"] for row in good])
    raw = points[:, 2]
    height = np.array([np.median(raw[max(0, k - 1) : k + 2]) for k in range(len(good))])
    level = np.median(height[:5])
    lift = next(
        (
            k
            for k in range(len(good) - LIFT_AHEAD)
            if height[k + 1] - level > LIFT_M and height[k + LIFT_AHEAD] - level > 2 * LIFT_M and np.all(height[k + 1 : k + LIFT_AHEAD + 1] - level > LIFT_M / 2)
        ),
        None,
    )
    if lift is None:
        return {"status": "the object is not seen to rise"}
    before = slice(max(0, lift - 5), lift + 1)
    grasp = [*np.median(points[before, :2], axis=0).tolist(), float(height[before].min())]
    if index[-1] < frames - 1 - 3 * REST_FRAMES:
        return {"status": "the object is not seen at the end"}
    end = np.median(points[-REST_FRAMES:], axis=0)
    above = [k for k in range(lift + 1, len(good)) if raw[k] - end[2] > ABOVE_REST_M]
    if not above:
        return {"status": "the object does not rise above its resting place"}
    last = above[-1]
    if last >= len(good) - 1:
        return {"status": "the object is not seen coming to rest"}
    if np.abs(raw[last + 1 :] - end[2]).max() > DRIFT_M:
        return {"status": "the track does not stay at the resting place"}

    def speed(k: int) -> float:
        return float((raw[k] - raw[k + 1]) / max(stamp[k + 1] - stamp[k], 1e-3))

    fell = speed(last) >= FALL_MPS
    release = last
    while fell and release > lift + 1 and speed(release - 1) >= FALL_MPS:
        release -= 1
    if not fell:
        release = last + 1
    return {
        "status": "carried",
        "lift_frame": int(index[lift]),
        "release_frame": int(index[release]),
        "rest_frame": int(index[last + 1]),
        "grasp_m": grasp,
        "release_m": [float(points[release, 0]), float(points[release, 1]), float(raw[release])],
        "rest_m": end.tolist(),
        "rise_m": float(raw[release] - grasp[2]),
        "travel_m": (points[release, :2] - np.array(grasp[:2])).tolist(),
        "drop_m": float(raw[release] - end[2]),
        "set_down": bool(not fell),
        "frames": len(good),
    }


def _picture_axis(mask) -> dict[str, Any] | None:
    """Centre, long axis, end offsets, width and elongation of a mask's largest 8-connected component, in pixels."""
    from scipy import ndimage

    marked, count = ndimage.label(np.asarray(mask) != 0, structure=np.ones((3, 3), dtype=int))
    if not count:
        return None
    rows, columns = np.nonzero(marked == 1 + int(np.argmax(np.bincount(marked.ravel())[1:])))
    if len(rows) < 3:
        return None
    points = np.column_stack([columns + 0.5, rows + 0.5])
    centre = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((points - centre).T))
    axis = vectors[:, 1]
    along, across = (points - centre) @ axis, (points - centre) @ vectors[:, 0]
    low, high = np.percentile(along, [1, 99])
    width = 2 * float(np.percentile(np.abs(across), 90))
    return {"centre": centre, "axis": axis, "ends": (float(low), float(high)), "width": width, "elongation": float((high - low) / max(width, 1e-6))}


def rod_axis(cameras: Mapping[str, Mapping[str, Any]], masks: Mapping[str, Any]) -> dict[str, Any]:
    """A rod's centre, direction, length and radius from its mask in each view, or the reason it is not a rod.

    `masks` maps each view to a full-resolution mask. The direction points upward or level.
    """
    views = {view: _picture_axis(masks[view]) if masks.get(view) is not None else None for view in VIEWS}
    if any(views[view] is None for view in VIEWS):
        return {"status": "mask missing in a view"}
    if max(views[view]["elongation"] for view in VIEWS) < ROD_ELONGATED:
        return {"status": "not long enough in either view", "elongation": [views[view]["elongation"] for view in VIEWS]}
    normals, origins, centre_rays = [], [], []
    for view in VIEWS:
        origin, toward_centre = pixel_ray(cameras[view], views[view]["centre"])
        _, toward_axis = pixel_ray(cameras[view], views[view]["centre"] + 40 * views[view]["axis"])
        normal = np.cross(toward_centre, toward_axis)
        normals.append(normal / np.linalg.norm(normal))
        origins.append(origin)
        centre_rays.append(toward_centre)
    direction = np.cross(normals[0], normals[1])
    meet = float(np.degrees(np.arcsin(min(1.0, np.linalg.norm(direction)))))
    if meet < ROD_MEET_DEG:
        return {"status": "the two views see the rod in nearly the same plane", "meet_deg": meet}
    direction = direction / np.linalg.norm(direction)
    met = closest_approach(origins[0], centre_rays[0], origins[1], centre_rays[1])
    if met is None:
        return {"status": "the two views see the rod in nearly the same plane", "meet_deg": meet}
    middle, gap = met
    point = np.linalg.solve(np.array([normals[0], normals[1], direction]), np.array([normals[0] @ origins[0], normals[1] @ origins[1], direction @ middle]))
    spans, radii = [], []
    for view in VIEWS:
        ends = []
        for offset in views[view]["ends"]:
            origin, heading = pixel_ray(cameras[view], views[view]["centre"] + offset * views[view]["axis"])
            between = point - origin
            a, b, c, d, e = direction @ direction, direction @ heading, heading @ heading, direction @ between, heading @ between
            ends.append(float((b * e - c * d) / (a * c - b * b)))
        spans.append(sorted(ends))
        depth = float((point - cameras[view]["pose"][:3, 3]) @ cameras[view]["pose"][:3, 2])
        radii.append(views[view]["width"] / 2 * depth / cameras[view]["fx"])
    trusted = [spans[k] for k, view in enumerate(VIEWS) if views[view]["elongation"] >= ROD_ELONGATED] or spans
    low, high = float(np.mean([span[0] for span in trusted])), float(np.mean([span[1] for span in trusted]))
    if direction[2] < 0:
        direction, low, high = -direction, -high, -low
    return {
        "status": "rod",
        "centre_m": (point + direction * (low + high) / 2).tolist(),
        "direction": direction.tolist(),
        "length_m": high - low,
        "radius_m": float(min(radii)),
        "tilt_deg": float(np.degrees(np.arcsin(abs(direction[2])))),
        "meet_deg": meet,
        "ray_gap_m": gap,
        "elongation": [views[view]["elongation"] for view in VIEWS],
    }


def frame_times(inputs: Path, view_record: Mapping[str, Any], view: str = VIEWS[0]) -> list[float]:
    """Seconds of a view's kept frames: from `timestamps.json` when the input has it, else at 15 frames a second."""
    kept = view_record["kept"]
    stamps_file = Path(inputs) / "timestamps.json"
    if stamps_file.is_file():
        stamps = json.loads(stamps_file.read_bytes()).get(view)
        if stamps:
            return [float(stamps[min(k, len(stamps) - 1)]) for k in kept]
    return [k / 15.0 for k in kept]


# ---------------------------------------------------------------- following the objects with the registry's models


def _kept_frames(path: Path, limit: int) -> tuple[list[np.ndarray], list[int], int]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise ValueError(f"no video frames in {path.name}")
    kept = sorted({int(i) for i in np.linspace(0, len(frames) - 1, min(limit, len(frames)))})
    return [frames[i] for i in kept], kept, len(frames)


def _overlap(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    shared = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return shared / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared, 1e-9)


def candidate_boxes(found, label: str, size: tuple[int, int], count: int = CANDIDATES) -> list[dict[str, Any]]:
    """The best boxes for the moved object: its own label first, then general names, without near-duplicates."""
    ordered = sorted(found, key=lambda hit: (hit.label != label, -float(hit.score)))
    boxes: list[dict[str, Any]] = []
    for hit in ordered:
        box = [float(v) for v in hit.box]
        if (box[2] - box[0]) * (box[3] - box[1]) > CANDIDATE_AREA_MAX * size[0] * size[1]:
            continue
        if all(_overlap(box, other["box"]) < CANDIDATE_OVERLAP_MAX for other in boxes):
            boxes.append({"box": box, "score": float(hit.score), "label": hit.label})
        if len(boxes) >= count:
            break
    return boxes


def _series(track, frames: int) -> tuple[list[dict[str, Any] | None], np.ndarray | None]:
    present = set(track.frames())
    series: list[dict[str, Any] | None] = []
    first = None
    for index in range(frames):
        mask = track.mask(index) if index in present else None
        if mask is None or not mask.any():
            series.append(None)
            continue
        rows, columns = np.nonzero(mask)
        series.append(
            {"area": int(mask.sum()), "centre": [float(columns.mean()), float(rows.mean())], "box": [int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())]}
        )
        if index == 0:
            first = np.asarray(mask, dtype=bool).copy()
    return series, first


def follow(
    inputs: Path,
    labels: Mapping[str, Any],
    *,
    surface_height_m: float | None = None,
    frames: int = FRAMES,
    candidates: int = CANDIDATES,
    detector: str = DETECTOR,
    segmenter: str = SEGMENTER,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Tracks (`v2e.demo-tracks/1`) and first-frame masks of the moved object and the target.

    `labels` gives the names of `moved` and `target`; a target named `table` is not looked for.
    `surface_height_m` is the height of the work surface in the base frame; with it a mover found
    in one view only is looked for in the other.
    """
    from openbeam_v2e.perception import registry
    from openbeam_v2e.perception.types import ObjectPrompt
    from openbeam_v2e.reconstruct.video import ArrayFrames

    inputs = Path(inputs)
    cameras = read_cameras(inputs)
    names = {role: clean_label(labels.get(role)) for role in ROLES}
    finder = registry.create("detection", "hf.detection", model_id=detector, min_score=CANDIDATE_MIN_SCORE)
    tracer = registry.create("segmentation", "sam2", model_id=segmenter)
    record: dict[str, Any] = {"schema": SCHEMA, "labels": names, "models": [finder.provenance().to_dict(), tracer.provenance().to_dict()], "views": {}}
    clips, found_tracks, first_masks = {}, {}, {}
    for view in VIEWS:
        images, kept, count = _kept_frames(inputs / f"{view}.mp4", frames)
        clip = ArrayFrames(images, fps=15.0)
        clips[view] = clip
        asked = [name for name in dict.fromkeys([names["moved"], *GENERAL_NAMES, names["target"]]) if name and name != "table"]
        found = finder.detect(clip.read(0), classes=asked)
        boxes = candidate_boxes([hit for hit in found if hit.label != names["target"] or hit.label == names["moved"]], names["moved"], clip.size, candidates)
        prompts = [ObjectPrompt(f"moved:{k}", 0, box=tuple(box["box"])) for k, box in enumerate(boxes)]
        target_hits = [hit for hit in found if hit.label == names["target"]] if names["target"] not in ("", "table") else []
        view_record: dict[str, Any] = {"size": list(clip.size), "video_frames": count, "kept": kept, "candidates": boxes, "tracks": {}}
        if target_hits:
            best = max(target_hits, key=lambda hit: hit.score)
            view_record["target_box"] = {"box": [float(v) for v in best.box], "score": float(best.score)}
            prompts.append(ObjectPrompt("target", 0, box=tuple(float(v) for v in best.box)))
        found_tracks[view], first_masks[view] = {}, {}
        if prompts:
            result = tracer.segment(clip, prompts, list(range(len(clip))))
            for prompt in prompts:
                series, first = _series(result.track(prompt.object_id), len(clip))
                found_tracks[view][prompt.object_id] = series
                first_masks[view][prompt.object_id] = first
        record["views"][view] = view_record

    choice = pick_moved({view: {name: series for name, series in found_tracks[view].items() if name.startswith("moved:")} for view in VIEWS}, cameras)
    chosen = dict(zip(VIEWS, choice["pair"])) if choice.get("pair") else {}
    rule = "moves in both views" if chosen else None
    having = [view for view in VIEWS if choice["movers"][view]]
    if not chosen and surface_height_m is not None and len(having) == 1:
        view = having[0]
        other = next(v for v in VIEWS if v != view)
        name = min(choice["movers"][view], key=lambda n: int(n.split(":")[1]))  # the best-ranked detection among the movers
        seen = mover(found_tracks[view][name])
        box = other_view_box(cameras, view, seen["first"], surface_height_m, other)
        if box is not None:
            result = tracer.segment(clips[other], [ObjectPrompt("moved:found", 0, box=tuple(box))], list(range(len(clips[other]))))
            series, first = _series(result.track("moved:found"), len(clips[other]))
            again = mover(series)
            if again is not None:
                met = closest_approach(*pixel_ray(cameras[view], seen["first"]), *pixel_ray(cameras[other], again["first"]))
                together = moving_together(seen["travel"], again["travel"])
                if met is not None and met[1] < PAIR_GAP_MAX_M and together >= PAIR_TOGETHER_MIN:
                    found_tracks[other]["moved:found"], first_masks[other]["moved:found"] = series, first
                    chosen, rule = {view: name, other: "moved:found"}, "moves in one view, found by its place in the other"
                    choice.update(start_m=met[0].tolist(), ray_gap_m=met[1], together=together, other_view_box=box)
    if not chosen:
        chosen = {view: "moved:0" for view in VIEWS if "moved:0" in found_tracks[view]}
        rule = "best detection of the label (no candidate is seen to move)"
    record["moved_chosen_by"] = rule
    record["moved_choice"] = {key: value for key, value in choice.items() if key != "pair"} | {"chosen": chosen}
    masks: dict[str, np.ndarray] = {}
    for view in VIEWS:
        tracks = record["views"][view]["tracks"]
        if view in chosen:
            tracks["moved"] = found_tracks[view][chosen[view]]
            if first_masks[view].get(chosen[view]) is not None:
                masks[f"{view}/moved"] = first_masks[view][chosen[view]]
        if "target" in found_tracks[view]:
            tracks["target"] = found_tracks[view]["target"]
            if first_masks[view].get("target") is not None:
                masks[f"{view}/target"] = first_masks[view]["target"]
    return record, masks


def save(folder: Path, tracks: Mapping[str, Any], masks: Mapping[str, np.ndarray]) -> None:
    """Write `demo-tracks.json` and `demo-masks.npz` into a new folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / TRACKS_FILE).write_text(json.dumps(tracks, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(folder / MASKS_FILE, **{key: np.asarray(mask, dtype=bool) for key, mask in masks.items()})


def load(path: Path) -> dict[str, Any]:
    """Tracks from a `demo-tracks.json`, or from a folder that holds one."""
    path = Path(path)
    tracks = json.loads((path / TRACKS_FILE if path.is_dir() else path).read_bytes())
    if "views" not in tracks:
        raise ValueError(f"{path} holds no tracks")
    return tracks


def surface_height(baseline: Path) -> float | None:
    """The top of the baseline scene's work surface: its `table` body, else its widest top-level body over 0.45 m."""
    from openbeam_v2e.reconstruct.demo_placement import body_bounds, load_scene

    bounds = body_bounds(*load_scene(Path(baseline) / "scene.xml"))
    if "table" in bounds:
        return float(bounds["table"]["max"][2])
    wide = {name: max(np.subtract(box["max"][:2], box["min"][:2])) for name, box in bounds.items()}
    name = max(wide, key=wide.get, default=None)
    return float(bounds[name]["max"][2]) if name is not None and wide[name] > 0.45 else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "baseline", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--frames", type=int, default=FRAMES, help="evenly spaced frames followed per video")
    parser.add_argument("--detector", default=DETECTOR, help="open-vocabulary detection model")
    parser.add_argument("--segmenter", default=SEGMENTER, help="SAM 2 model")
    args = parser.parse_args()
    manifest = json.loads((args.baseline / "objects.json").read_bytes())
    found, first = follow(
        args.input,
        {entry["id"]: entry.get("label") for entry in manifest["objects"]},
        surface_height_m=surface_height(args.baseline),
        frames=args.frames,
        detector=args.detector,
        segmenter=args.segmenter,
    )
    save(args.output, found, first)
    print(json.dumps({"moved_chosen_by": found["moved_chosen_by"], "views": {view: sorted(found["views"][view]["tracks"]) for view in VIEWS}}))
