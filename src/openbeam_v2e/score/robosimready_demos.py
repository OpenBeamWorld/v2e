# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Public DROID appearance and replay subscore from independently bound native reports."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from openbeam_v2e.schema import jsonio
from .robosimready_files import submission_inventory


COMPONENTS = ("held_out_wrist", "given_scene", "moved_region", "target_region")
MEASURES = (*COMPONENTS, "interaction")
_CHECK_ORDER = ("contact_points", "free_space", "replay_outcome")
# Canonical {repository-relative Python source path: SHA-256 of its Git bytes}, 103 files at 7f2aa14.
PUBLIC_DEMO_SOURCE_SHA256 = "2b5cca58e0886122c925b869f413a74068f6e8429b6d969ed48dc89305e644d4"


def replay_diagnostics(replay):
    """Extract measured gripper evidence, retaining missing values from either engine."""
    fields = {
        "contact_points": {
            bool: ("grasp_hit", "position_ok", "width_ok", "release_ok"),
            float: ("logged_opening_m", "width_m", "width_error_m", "position_error_m",
                    "release_xy_error_m", "release_z_error_m"),
        },
        "free_space": {
            int: ("contact_steps", "first_contact_step"),
            float: ("max_contact_force_n",),
        },
        "replay_outcome": {
            bool: ("rose_with_gripper", "relation_ok"),
            float: ("flange_rise_m", "object_rise_m", "slip_in_gripper_m", "mean_pad_force_n"),
        },
    }
    result = {}
    for section, groups in fields.items():
        for kind, names in groups.items():
            for name in names:
                value = replay[section].get(name)
                if value is not None:
                    if kind is float:
                        valid = type(value) in (int, float) and math.isfinite(value)
                        if name not in ("flange_rise_m", "object_rise_m"):
                            valid = valid and value >= 0
                    elif kind is int:
                        valid = type(value) is int and value >= 0
                    else:
                        valid = type(value) is bool
                    if not valid:
                        raise ValueError(f"invalid demo replay measurement {name}")
                result[name] = value
    return result


def _evidence(report, report_path, report_sha256):
    parent = Path(report_path).parent.resolve()
    receipt = parent / "demo-evidence.json"
    evidence = {"source_bound": False, "status": "missing_receipt"}
    if receipt.is_symlink() or not receipt.resolve().is_relative_to(parent):
        raise ValueError("demo evidence receipt escapes the report directory")
    if not receipt.is_file():
        return evidence
    raw = receipt.read_bytes()
    entry = jsonio.loads(raw.decode("utf-8"))
    evidence["receipt_sha256"] = hashlib.sha256(raw).hexdigest()
    if not isinstance(entry, dict) or entry.get("schema") != "v2e.robosimready-demo-evidence/1":
        raise ValueError("invalid demo evidence receipt")
    cohort = entry.get("cohort")
    if not isinstance(cohort, str) or not cohort.strip():
        raise ValueError("demo evidence needs a cohort identifier")
    evidence["cohort"] = cohort
    expected = {k: report[k] for k in ("episode", "engine", "protocol_sha256")}
    expected.update(report_sha256=report_sha256, evaluator_source_sha256=PUBLIC_DEMO_SOURCE_SHA256)
    for key, value in expected.items():
        if entry.get(key) != value:
            evidence["status"] = "mismatched_" + key
            return evidence
    files = submission_inventory(parent)
    if files is None:
        evidence["status"] = "missing_submission_directory"
        return evidence
    digest = jsonio.canonical_sha256(files)
    evidence.update(submission_map_sha256=digest, submission_files=len(files),
                    evaluator_source_sha256=PUBLIC_DEMO_SOURCE_SHA256)
    if entry.get("submission_map_sha256") != digest:
        evidence["status"] = "mismatched_submission"
        return evidence
    scene = "scene.xml" if report["engine"] == "mujoco" else "scene.usda"
    if report["status"] == "no_scene":
        supported = scene not in files and report.get("error") == f"no {scene}"
    elif report["status"] == "rejected":
        reasons = report.get("rejected")
        supported = (scene in files and isinstance(reasons, list) and bool(reasons)
                     and all(isinstance(r, str) and r.strip() for r in reasons)
                     and ("no objects.json" not in reasons or "objects.json" not in files))
    elif report["status"] == "unloadable":
        supported = scene in files and isinstance(report.get("error"), str) and bool(report["error"].strip())
    else:
        supported = scene in files and "objects.json" in files
    evidence.update(source_bound=supported, status="verified" if supported else "unconfirmed_submission_outcome",
                    entrypoint_sha256=files.get(scene))
    return evidence


def _ssim(block):
    """Return an explicit empty regional observation as zero. An absent metric stays unknown."""
    if not isinstance(block, dict) or "frames" not in block or "ssim" not in block:
        return None
    frames, value = block["frames"], block["ssim"]
    if type(frames) is not int or frames < 0:
        raise ValueError("invalid demo frame count")
    if value is None:
        return frames, None
    if (frames == 0 or type(value) not in (int, float) or not math.isfinite(value) or not -1 <= value <= 1):
        raise ValueError("invalid frame-supported demo SSIM")
    return frames, float(value)


def _appearance(static):
    wrist = static.get("held_out", {})
    given = static.get("given_views", {})
    scores = dict.fromkeys(COMPONENTS)
    explicit_missing = []
    if wrist.get("view") == "wrist":
        item = _ssim(wrist)
        if item is not None:
            scores["held_out_wrist"] = 0. if item[1] is None else item[1]
            if item[1] is None:
                explicit_missing.append("held_out_wrist")
    if given.get("views") != ["ext1", "ext2"]:
        return scores, explicit_missing
    by_view = given.get("by_view", {})
    for key, metric in (("scene", "given_scene"), ("moved", "moved_region"), ("target", "target_region")):
        summary = given.get("scene") if key == "scene" else given.get("object", {}).get(key)
        measured = _ssim(summary)
        pieces = [_ssim(by_view.get(camera, {}).get(key)) for camera in ("ext1", "ext2")]
        if measured is None or None in pieces:
            continue
        count = sum(n for n, value in pieces)
        present = [(n, val) for n, val in pieces if val is not None]
        weight = sum(n for n, val in present)
        value = math.fsum(n * val for n, val in present) / weight if weight else None
        agrees = (measured[1] is None and value is None) or (
            measured[1] is not None and value is not None and math.isclose(measured[1], value, rel_tol=1e-12, abs_tol=1e-12))
        if measured[0] != count or not agrees:
            raise ValueError(f"demo {key} disagrees with frame-weighted exterior views")
        scores[metric] = 0. if value is None else measured[1]
        if value is None:
            explicit_missing.append(metric)
    return scores, explicit_missing


def public_demo_item(report, row, *, report_path, report_sha256):
    """Bind one current-protocol demo report to an execution receipt and the actual submission bytes."""
    evidence = _evidence(report, report_path, report_sha256)
    values = dict.fromkeys(MEASURES)
    if evidence["source_bound"] and not row["evaluator_error"]:
        if row["reconstruction_failure"]:
            values = dict.fromkeys(MEASURES, 0.)
        else:
            scores, empty = _appearance(report.get("static", {}))
            values.update(scores, interaction=float(row["measurements"]["replay_passed"]))
            evidence["zero_credit_missing_ssim"] = empty
    result = {"public_demo_evidence": evidence, "public_demo_measures": values}
    if (evidence["source_bound"] and report["status"] == "scored"
            and row.get("replay_checks") == {"contact_points": False, "free_space": True, "replay_outcome": True}):
        result["release_height_diagnostic"] = _release_height(report, row.get("replay_diagnostics", {}))
    return result


def _release_height(report, measures):
    """Attribute a contact-only failure using the released ray tests and the episode's limits."""
    protocol = report.get("protocol")
    if not isinstance(protocol, dict) or jsonio.canonical_sha256(protocol) != report["protocol_sha256"]:
        return {"status": "unavailable_protocol"}
    limits = protocol.get("limits")
    if not isinstance(limits, dict):
        return {"status": "unavailable_limits"}
    position, width = limits.get("position_m"), limits.get("width_m")
    if any(type(x) not in (float, int) or not 0 < x < math.inf for x in (position, width)):
        return {"status": "unavailable_limits"}

    replay = report.get("dynamic", {}).get("tasks", {}).get("replay", {})
    over = replay.get("contact_points", {}).get("release_over_target")
    hit = measures.get("grasp_hit")
    verdicts = tuple(measures.get(k) for k in ("position_ok", "width_ok", "release_ok"))
    if any(type(x) is not bool for x in (over, hit, *verdicts)):
        return {"status": "unavailable_measurements"}
    if (not hit and any(verdicts[:2])) or (not over and verdicts[2]):
        return {"status": "inconsistent_measurements"}
    # No ray intersection legitimately leaves the corresponding distance errors absent.
    if not over or not hit:
        return {"status": "other_contact_failure"}
    p, w, xy, z = (measures.get(k) for k in ("position_error_m", "width_error_m",
                                             "release_xy_error_m", "release_z_error_m"))
    if None in (p, w, xy, z):
        return {"status": "unavailable_measurements"}
    expected = (p <= position, w <= width, xy <= position and z <= position)
    if verdicts != expected or all(expected):
        return {"status": "inconsistent_measurements"}
    if p > position or w > width or xy > position or z <= position:
        return {"status": "other_contact_failure"}
    return {"status": "confirmed", "release_over_target": over,
            "position_limit_m": position, "width_limit_m": width}


def _replay_breakdown(rows, protocols):
    """Count complete, source-bound verdicts only. A missing verdict has no pass pattern."""
    patterns = {f"{i:03b}": 0 for i in range(8)}
    excluded = dict.fromkeys(("missing_report", "unverified", "evaluator_error",
                              "reconstruction_failure", "unavailable_checks"), 0)
    height_only = {"confirmed_z_errors_m": {}, "other_contact_failures": 0, "unavailable": {}}
    recorded_task = {"measured_items": 0, "lift_passes": 0, "placement_passes": 0,
                     "lift_and_placement_passes": 0, "missing_components": [], "inconsistent_items": []}
    for item in protocols:
        row = rows.get(item)
        if row is None:
            excluded["missing_report"] += 1
        elif not row["public_demo_evidence"]["source_bound"]:
            excluded["unverified"] += 1
        elif row.get("evaluator_error"):
            excluded["evaluator_error"] += 1
        elif row.get("reconstruction_failure"):
            excluded["reconstruction_failure"] += 1
        else:
            checks = row.get("replay_checks", {})
            if any(type(checks.get(k)) is not bool for k in _CHECK_ORDER):
                excluded["unavailable_checks"] += 1
                continue
            pattern = "".join("1" if checks[k] else "0" for k in _CHECK_ORDER)
            patterns[pattern] += 1
            measures = row.get("replay_diagnostics", {})
            lift = measures.get("rose_with_gripper")
            placed = measures.get("relation_ok")
            if type(lift) is not bool or type(placed) is not bool:
                recorded_task["missing_components"].append(item)
            elif (lift and placed) != checks["replay_outcome"]:
                recorded_task["inconsistent_items"].append(item)
            else:
                recorded_task["measured_items"] += 1
                recorded_task["lift_passes"] += lift
                recorded_task["placement_passes"] += placed
                recorded_task["lift_and_placement_passes"] += lift and placed
            if pattern == "011":
                status = row.get("release_height_diagnostic", {}).get("status", "unavailable_measurements")
                if status == "confirmed":
                    height_only["confirmed_z_errors_m"][item] = row["replay_diagnostics"]["release_z_error_m"]
                elif status == "other_contact_failure":
                    height_only["other_contact_failures"] += 1
                else:
                    height_only["unavailable"][item] = status
    return {"eligible_items": len(protocols), "measured_items": sum(patterns.values()),
            "excluded": excluded, "check_order": list(_CHECK_ORDER), "pass_combinations": patterns,
            "failed_checks": {"exactly_one": sum(n for s, n in patterns.items() if s.count("0") == 1),
                              "two_or_more": sum(n for s, n in patterns.items() if s.count("0") >= 2),
                              "all_three": patterns["000"]},
            "release_height_only": height_only, "recorded_task_outcomes": recorded_task}


def public_demo_score(rows, protocols):
    """Aggregate per episode before combining equally weighted appearance components and binary replay."""
    cohorts = {r["public_demo_evidence"]["cohort"] for r in rows.values() if r["public_demo_evidence"]["source_bound"]}
    if len(cohorts) > 1:
        raise ValueError("demo evidence combines distinct source-bound cohorts")
    count = len(protocols)
    components = {}
    for name in MEASURES:
        values = {i: row["public_demo_measures"][name] for i, row in rows.items()}
        missing = [i for i in protocols if values.get(i) is None]
        points = math.fsum(v for v in values.values() if v is not None)
        components[name] = {"eligible_items": count, "verified_items": count - len(missing), "unverified_ids": missing,
                            "confirmed_points": points, "score_0_100": 100 * points / count if count and not missing else None}
    scores = [components[k]["score_0_100"] for k in COMPONENTS]
    appearance = math.fsum(scores) / len(scores) if None not in scores else None
    interaction = components["interaction"]["score_0_100"]
    complete = appearance is not None and interaction is not None
    return {"complete": complete, "cohort": next(iter(cohorts), None), "components": components,
            "replay_breakdown": _replay_breakdown(rows, protocols),
            "appearance_0_100": appearance, "interaction_0_100": interaction,
            "demo_track_score_0_100": (appearance + interaction) / 2 if complete else None,
            "required_evaluator_source_sha256": PUBLIC_DEMO_SOURCE_SHA256}
