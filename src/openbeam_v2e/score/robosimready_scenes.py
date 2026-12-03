# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Room-level bounded measures for the public RoboSimReady Table S5 protocol."""
from __future__ import annotations

import math


COMPONENTS = ("recall", "correct_type", "ssim", "fscore_5cm", "fscore_10cm", "dynamic", "interaction")


def _fraction(value, label, *, minimum=0):
    if type(value) not in (float, int) or not math.isfinite(value) or not minimum <= value <= 1:
        raise ValueError(f"invalid room {label}")
    return float(value)


def _check_close(saved, expected, label):
    if type(saved) not in (float, int) or not math.isclose(saved, expected, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"room {label} disagrees with its rows")
    return expected


def _body_type(block, truth_hash):
    if block.get("status") != "computed":
        return None
    if block.get("groundtruth_sha256") != truth_hash:
        raise ValueError("room body types use a different reference")
    rigid, soft = block["objects"], block["deformables"]
    if any(type(r["correct"]) is not bool for r in rigid):
        raise ValueError("invalid rigid body type verdict")
    if any(type(r[k]) is not int for r in soft for k in ("correct", "count")) or any(
            not 0 <= r["correct"] <= r["count"] for r in soft):
        raise ValueError("invalid deformable body type counts")
    counts = (sum(r["correct"] for r in rigid), len(rigid),
              sum(r["correct"] for r in soft), sum(r["count"] for r in soft))
    for key, expected in zip(("rigid_correct", "rigid_total", "deformable_correct", "deformable_total"), counts):
        if type(block.get(key)) is not int or block[key] != expected:
            raise ValueError(f"room {key} disagrees with its body type rows")
    correct_rigid, total_rigid, correct_soft, total_soft = counts
    total = total_rigid + total_soft
    return (correct_rigid + correct_soft) / total if total else 0.


def _room_task_rate(block, protocol):
    """Validate both profiles, including chains and the resolved standalone approach catalog."""
    if "results" not in block:
        return None
    source = protocol["standalone_approach_selection"]
    selection = block.get("approach_selection")
    if selection is None:
        return None
    selected = [r["gt_id"] for r in selection["selected"]]
    excluded = [*selection["excluded_unmatched"], *selection["excluded_no_collision"], *selection["excluded_budget"]]
    known = {o["id"] for o in source["source_objects"]}
    eligible_count = len(selected) + len(selection["excluded_budget"])
    if (len(selected) + len(excluded) != len(known) or set(selected + excluded) != known
            or selection["gt_count"] != len(known) or selection["matched_count"] != len(known) - len(selection["excluded_unmatched"])
            or selection["eligible_count"] != eligible_count or selection["budget"] != source["budget_per_scene"]
            or selection["selected_count"] != len(selected) or len(selected) != min(eligible_count, selection["budget"])):
        raise ValueError("room approach selection disagrees with its frozen catalog")
    profiles = protocol["track_definition"]["profiles"]
    expected = {(task["id"], profile, task["kind"]) for task in protocol["tasks"]
                if task["kind"] != "approach" or task["target_id"] in selected
                for profile in task.get("robot_profiles", profiles)}
    rows = block["results"]
    observed = {(r["task_id"], r["profile"], r["kind"]) for r in rows}
    if not observed <= expected:
        raise ValueError("unexpected room task, profile or kind")
    if not rows or observed != expected or any(r["status"] in ("evaluator_error", "evaluation_evidence_insufficient") for r in rows):
        return None
    return sum(r["status"] == "pass" for r in rows) / len(rows)


def public_scene_measures(report, row, protocol, truth_hash):
    values = dict.fromkeys(COMPONENTS)
    identity = row["public_scene_evidence"]
    if (row["evaluator_error"] or not identity["evaluator_matches_release"]
            or identity["submission_status"] not in ("reported", "explicit_empty_rejection")):
        return values
    task_rate = _room_task_rate(report["dynamic"].get("tasks", {}), protocol)
    if row["measurements"]["loadable"] is False:
        if task_rate not in (None, 0.) or row["measurements"]["physics_valid"] is True:
            raise ValueError("unloadable room has successful physics or task evidence")
        if not isinstance(report.get("error"), str) or not report["error"].strip():
            return values
        return dict.fromkeys(COMPONENTS, 0.)
    static = report["static"]
    geo = static.get("geometry", {})
    objects = geo.get("objects", [])
    if objects:
        if any(type(o.get("matched")) is not bool for o in objects):
            raise ValueError("invalid room correspondence verdict")
        matched = sum(o["matched"] for o in objects)
        expected_ids = {o["id"] for o in protocol["standalone_approach_selection"]["source_objects"]}
        if (len(objects) != len(expected_ids) or {o["id"] for o in objects} != expected_ids
                or (geo["matched_objects"], geo["reference_objects"]) != (matched, len(objects))):
            raise ValueError("room correspondence counts disagree with reference objects")
        values["recall"] = _check_close(geo["annotated_object_recall"], matched / len(objects), "recall")
    values["correct_type"] = _body_type(geo.get("object_dynamics", {}), truth_hash)
    visual = static.get("visual", {})
    if visual.get("status") == "computed_provisional":
        frames = visual.get("frames", [])
        if frames:
            mean = math.fsum(_fraction(f["ssim"], "frame SSIM", minimum=-1) for f in frames) / len(frames)
            values["ssim"] = _check_close(visual["mean_ssim"], mean, "SSIM")
        cloud = visual.get("pointcloud", {})
        if cloud.get("status") == "computed_reported_only":
            if protocol["metrics"]["pointcloud"]["fscore_thresholds_m"] != [.05, .1]:
                raise ValueError("unexpected room point-cloud thresholds")
            for k in ("fscore_5cm", "fscore_10cm"):
                values[k] = _fraction(cloud[k], k)
    elif (visual.get("status") == "not_measured" and values["recall"] == 0.
          and visual.get("reason") == "no source registration; source cameras cannot be placed"):
        values.update(ssim=0., fscore_5cm=0., fscore_10cm=0.)
    valid = row["measurements"]["physics_valid"]
    values["dynamic"] = None if valid is None else float(valid)
    if task_rate is not None:
        values["interaction"] = task_rate if row["measurements"]["sim_ready"] else 0.
    return values


def public_scene_score(rows, protocols):
    components = {}
    for key in COMPONENTS:
        measured = {i: r["public_scene_measures"][key] for i, r in rows.items() if r["public_scene_measures"][key] is not None}
        missing = [i for i in protocols if i not in measured]
        total = math.fsum(measured.values())
        components[key] = {"eligible_items": len(protocols), "verified_items": len(measured), "unverified_ids": missing,
                           "confirmed_points": total, "score_0_100": None if missing else 100 * total / len(protocols)}
    categories = {}
    for category, names in {"layout": ("recall", "correct_type"), "appearance": ("ssim",),
                            "geometry": ("fscore_5cm", "fscore_10cm"), "dynamic": ("dynamic",),
                            "interaction": ("interaction",)}.items():
        scores = [components[k]["score_0_100"] for k in names]
        categories[category] = None if None in scores else math.fsum(scores) / len(scores)
    complete = None not in categories.values()
    score = None
    if complete:
        other = math.fsum(categories[k] for k in ("layout", "appearance", "geometry", "dynamic")) / 4
        score = (categories["interaction"] + other) / 2
    return {"complete": complete, "components": components, "categories_0_100": categories,
            "scene_track_score_0_100": score}
