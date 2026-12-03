# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Import one cohort of upstream RoboSimReady evaluator reports against its frozen release."""
from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path
import re

from openbeam_v2e.schema import jsonio


ITEM = {"objects": "case_id", "scenes": "scene_id", "demos": "episode"}
TASK_STATUSES = ("pass", "reconstruction_failure", "task_failure", "executor_inconclusive", "no_reachable_placement",
                 "no_collision_free_path", "evaluator_error", "evaluation_evidence_insufficient")
REPLAY = ("contact_points", "free_space", "replay_outcome")


def require(condition, text):
    if not condition:
        raise ValueError(text)


def pinned_json(path, expected):
    raw = path.read_bytes()
    # Git may have checked the release's LF text out with CRLF on Windows.
    digests = {hashlib.sha256(data).hexdigest() for data in (raw, raw.replace(b"\r\n", b"\n"))}
    require(expected in digests, f"release file checksum mismatch: {path.name}")
    return jsonio.loads(raw.decode("utf-8"))


def catalog(checkout, track_filter, engine_filter):
    folder = Path(checkout) / "data" / "benchmark"
    manifest = jsonio.load(folder / "MANIFEST.json")
    require(manifest.get("benchmark") == "robosimready", "expected RoboSimReady benchmark manifest")
    engines, tracks = manifest["engines"], manifest["item_ids"]
    require(set(tracks) == set(ITEM) and all(isinstance(e, str) and re.fullmatch("[a-z][a-z0-9_-]*", e) and isinstance(v, str)
            for e, v in engines.items()) and engines, "invalid benchmark track/engine manifest")
    require(track_filter is None or track_filter in tracks, f"unknown benchmark track {track_filter!r}")
    require(engine_filter is None or engine_filter in engines, f"unknown benchmark engine {engine_filter!r}")
    checks = pinned_json(folder / "CHECKSUMS.json", manifest["checksums"]["sha256"])
    groups = {}
    for track, ids in tracks.items():
        require(isinstance(ids, list) and ids and all(isinstance(x, str) and x for x in ids)
                and len(set(ids)) == len(ids) == manifest["items"][track], f"invalid {track} item inventory")
        for engine, version in engines.items():
            if track_filter not in (None, track) or engine_filter not in (None, engine):
                continue
            key = f"frozen/{track}/{engine}.json"
            entry = manifest["frozen"][key]
            require(entry["sha256"] == checks[key], f"manifest/checksums disagree for {key}")
            frozen = pinned_json(folder / key, entry["sha256"])
            require((frozen["track"], frozen["engine"], frozen["engine_version"]) == (track, engine, version),
                    f"frozen track/engine/version mismatch for {key}")
            require(set(ids) == set(frozen["protocols"]) == set(entry["protocols"]), f"frozen item inventory mismatch for {key}")
            hashes = {}
            for item in ids:
                protocol = frozen["protocols"][item]
                embedded_id = protocol[ITEM[track]] if track != "demos" else protocol["episode"]["id"]
                require(embedded_id == item, f"mismatched frozen item ID {item}")
                embedded_engine = protocol.get("track") if track == "scenes" else protocol.get("engine")
                require(embedded_engine in (None, engine) and protocol.get("engine_version", version) == version,
                        f"mismatched frozen engine for {item}")
                h = jsonio.canonical_sha256(protocol)
                require(h == entry["protocols"][item], f"canonical protocol digest mismatch for {track}/{engine}/{item}")
                hashes[item] = h
            groups[track, engine] = {"version": version, "protocols": hashes}
    return groups, manifest


def task_summary(counter):
    total = sum(counter.values())
    available = total - counter["reconstruction_failure"]
    return {"task_denominator": total, "counts": {k: counter[k] for k in TASK_STATUSES},
            "task_reconstruction_coverage": available / total if total else None,
            "end_to_end_success_rate": counter["pass"] / total if total else None,
            "conditional_success_rate": counter["pass"] / available if available else None}


def same(actual, expected):
    if type(expected) is float:
        return type(actual) in (int, float) and math.isfinite(actual) and math.isclose(actual, expected, abs_tol=1.e-12)
    return type(expected) is type(actual) and actual == expected


def check_summary(saved, measured, context):
    require(isinstance(saved, dict), f"malformed {context} summary")
    for k, value in measured.items():
        if isinstance(value, dict):
            check_summary(saved.get(k), value, context)
        else:
            require(k in saved and same(saved[k], value), f"{context} summary disagrees with measured {k}")


def tasks_from_rows(block):
    if "results" not in block:
        require(block.get("status") in (None, "not_run", "evaluator_error"), "missing task result rows")
        return None
    require(isinstance(block["results"], list), "malformed task results")
    counts, seen = Counter(), set()
    for row in block["results"]:
        task, profile, status = row["task_id"], row["profile"], row["status"]
        require(isinstance(task, str) and task and isinstance(profile, str) and profile and status in TASK_STATUSES,
                "invalid official task identity or status")
        require((task, profile) not in seen, f"duplicate task {task} for {profile}")
        seen.add((task, profile))
        counts[status] += 1
    measured = task_summary(counts)
    if "summary" in block:
        check_summary(block["summary"], measured, "task")
    return measured


def demo_outcome(report):
    status = report["status"]
    require(status in ("scored", "no_scene", "rejected", "unloadable", "evaluator_error"),
            f"invalid demo status {status!r}")
    result = {"outcome": status, "reconstruction_failure": status in ("no_scene", "unloadable", "rejected"),
              "evaluator_error": status == "evaluator_error", "measurements": {}}
    if status == "scored":
        tasks = report["dynamic"]["tasks"]
        checks = {k: tasks["replay"][k]["pass"] for k in REPLAY}
        require(all(type(x) is bool for x in checks.values()), "invalid measured demo replay check")
        passed = all(checks.values())
        check_summary(tasks, {"verdict": checks, "passed": passed}, "demo replay")
        result["replay_checks"] = checks
    else:
        passed = False
    check_summary(report, {"passed": passed}, "demo")
    result["measurements"]["replay_passed"] = None if status == "evaluator_error" else passed
    return result


def deformable_probe(report):
    """Read the paired poke and no-contact result from a deformable object report."""
    physics = report["dynamic"].get("physics", {})
    deformation = physics.get("deformation") or {}
    if report.get("evaluation_error") or not deformation:
        return {"status": "unavailable", "deformable": None,
                "reason": report.get("evaluation_error") or physics.get("reason") or "no_probe_result"}
    status, verdict = deformation["status"], deformation["deformable"]
    require(status in ("computed", "inconclusive", "unavailable"), "invalid deformation status")
    require(type(verdict) is bool if status == "computed" else verdict is None, "invalid deformation verdict")
    paired = deformation.get("paired") or {}
    dent = paired.get("contact_dent") or {}
    numeric = {}
    for key in ("peak_dent_m", "hold_dent_m", "hold_force_N", "hold_contact_fraction", "contact_stiffness_N_per_m"):
        value = dent.get(key)
        if value is not None:
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"invalid probe {key}")
            numeric[key] = value
    if "hold_contact_fraction" in numeric:
        require(numeric["hold_contact_fraction"] <= 1., "invalid probe hold_contact_fraction")
    if deformation.get("basis") == "contact_dent":
        require(paired.get("reference") == "no_contact" and dent.get("status") == "computed",
                "deformation verdict lacks paired contact evidence")
        require(type(dent.get("deformed")) is bool, "invalid paired dent verdict")
        require("contact_held" not in dent or type(dent["contact_held"]) is bool, "invalid probe hold verdict")
        require(status == ("inconclusive" if dent.get("contact_held") is False else "computed"),
                "deformation status disagrees with paired contact evidence")
        expected = None if dent.get("contact_held") is False else dent["deformed"]
        require(verdict is expected, "deformation verdict disagrees with paired contact evidence")
        for key in ("peak_dent_m", "contact_stiffness_N_per_m"):
            check_summary(deformation, {key: dent.get(key)}, "deformation")
    summary = report.get("summary", {})
    for key, value in (("deformable", verdict), ("contact_dent_m", deformation.get("peak_dent_m")),
                       ("contact_stiffness_N_per_m", deformation.get("contact_stiffness_N_per_m"))):
        if key in summary:
            check_summary(summary, {key: value}, "deformation")
    return {"status": status, "deformable": verdict, "basis": deformation.get("basis"),
            "reason": deformation.get("reason") or paired.get("reason"), **numeric}


def object_or_scene(report):
    loaded = report.get("loadable")
    require(type(loaded) is bool or loaded is None, "invalid native loadable field")
    static, dynamic = report["static"], report["dynamic"]
    error = bool(report.get("evaluation_error"))
    measures = {"loadable": loaded, "sim_ready": None, "physics_valid": None}
    if error:  # Upstream discards the verdict on an evaluator fault, even when an asset loaded.
        return {"outcome": "evaluator_error", "evaluator_error": True, "reconstruction_failure": False,
                "measurements": measures}
    require(type(loaded) is bool, "native load outcome unavailable without an evaluator fault")
    tasks = dynamic.get("tasks", {})
    task = tasks_from_rows(tasks)
    physics = dynamic.get("physics", {})
    ready = static.get("sim_ready") if loaded else False
    valid = physics.get("valid")
    require(type(ready) is bool and (valid is None or type(valid) is bool), "invalid native readiness or physics verdict")
    require(not ready or valid is True, "sim_ready requires valid dynamic physics")
    if loaded and report.get("material") == "deformable":
        require(ready == bool(valid), "deformable readiness differs from dynamic physics")
    if ready and report["track"] == "scenes":
        require(static.get("visual", {}).get("status") == "computed_provisional", "scene readiness requires computed visual evidence")
    measures.update(sim_ready=ready, physics_valid=valid)
    summary = report.get("summary", {})
    for key, val in (("loadable", loaded), ("sim_ready", ready), ("dynamic_physics_valid", valid)):
        if key in summary:
            check_summary(summary, {key: val}, report["track"])
    if summary.get("dynamic_tasks") is not None:
        require(task is not None, "published task summary has no raw task results")
        check_summary(summary["dynamic_tasks"], task, report["track"])
    counts = task["counts"] if task else {}
    geometry = static.get("geometry", {})
    diagnostics = {k: geometry.get(k) for k in ("annotated_object_recall", "mean_relative_size_error",
                   "mean_center_error_m", "mass_relative_error")}
    shape = geometry.get("shape", {})
    if shape.get("status") == "computed":
        diagnostics.update({k: shape.get(k) for k in ("chamfer_m", "f_score")})
    numeric = {k: v for k, v in diagnostics.items() if v is not None}
    require(all(type(v) in (int, float) and math.isfinite(v) for v in numeric.values()), "invalid static geometry metric")
    fault = (bool(counts.get("evaluator_error")) or tasks.get("status") == "evaluator_error"
             or static.get("visual", {}).get("status") == "evaluator_error" or physics.get("status") == "evaluator_error")
    return {"outcome": "ready" if ready else "not_ready" if loaded else "unloadable",
            "reconstruction_failure": not loaded or bool(counts.get("reconstruction_failure")),
            "evaluator_error": fault, "measurements": measures, "static_geometry": numeric, "tasks": task,
            "task_status": tasks.get("status", "reported" if task is not None else "unmeasured")}


def aggregate(rows, expected, track):
    statuses = Counter(r["outcome"] for r in rows.values())
    reported = len(rows)
    keys = ("replay_passed",) if track == "demos" else ("loadable", "sim_ready", "physics_valid")
    measurements = {}
    for key in keys:
        values = [r["measurements"][key] for r in rows.values() if r["measurements"][key] is not None]
        measurements[key] = {"positive": sum(values), "measured_items": len(values), "manifest_items": expected,
                             "positive_per_measured": sum(values) / len(values) if values else None,
                             "confirmed_positive_per_manifest_item": sum(values) / expected}
    counts = Counter()
    task_items = 0
    for r in rows.values():
        if r.get("tasks") is not None:
            counts.update(r["tasks"]["counts"])
            task_items += 1
    geometry = {}
    for key in sorted({k for r in rows.values() for k in r.get("static_geometry", {})}):
        values = [r["static_geometry"][key] for r in rows.values() if key in r.get("static_geometry", {})]
        geometry[key] = {"mean": math.fsum(values) / len(values), "measured_items": len(values)}
    result = {"manifest_items": expected, "reported_items": reported, "missing_items": expected - reported,
            "report_coverage": reported / expected, "outcomes": dict(statuses),
            "items_with_reconstruction_failure": sum(r["reconstruction_failure"] for r in rows.values()),
            "items_with_evaluator_error": sum(r["evaluator_error"] for r in rows.values()),
            "measurements": measurements, "static_geometry": geometry, "items_reporting_task_rows": task_items,
            "reported_task_rows": task_summary(counts) if task_items else None}
    if track == "objects":
        probes = [row["deformation_probe"] for row in rows.values() if "deformation_probe" in row]
        verdicts = [probe["deformable"] for probe in probes if probe["deformable"] is not None]
        result["deformation_probes"] = {
            "reported_deformable_objects": len(probes),
            "status_counts": dict(Counter(probe["status"] for probe in probes)),
            "soft_objects": sum(verdicts), "measured_verdicts": len(verdicts),
            "soft_per_measured": sum(verdicts) / len(verdicts) if verdicts else None}
    return result


def score_robosimready_suite(run, *, benchmark_checkout, track=None, engine=None):
    """Compare official, unmodified report cohorts without executing benchmark or submission code."""
    root = Path(run).resolve()
    require(root.is_dir(), "robosimready-suite requires a directory of official report.json files")
    groups, manifest = catalog(benchmark_checkout, track, engine)
    rows = {key: {} for key in groups}
    for path in sorted(root.rglob("report.json")):
        require(path.resolve().is_relative_to(root), "official report path escapes supplied directory")
        try:
            raw = path.read_bytes()
            report = jsonio.loads(raw.decode("utf-8"))
            t, e = report["track"], report["engine"]
            require(t in ITEM and e in manifest["engines"], "unknown official report track or engine")
            if (t, e) not in groups:
                continue
            group = groups[t, e]
            item = report[ITEM[t]]
            require(item in group["protocols"], f"unknown manifest item {item}")
            relative = path.relative_to(root)
            known = set(manifest["item_ids"][t]).intersection(relative.parts[:-1])
            require(not known or known == {item}, "report path disagrees with item identity")
            require(item not in rows[t, e], f"duplicate report for {t}/{e}/{item}; supply one cohort")
            require(report["engine_version"] == group["version"], "report engine_version differs from frozen release")
            require(report["protocol_sha256"] == group["protocols"][item], "stale or mismatched frozen protocol_sha256")
            if "protocol" in report:
                require(jsonio.canonical_sha256(report["protocol"]) == report["protocol_sha256"], "embedded protocol mismatch")
            result = demo_outcome(report) if t == "demos" else object_or_scene(report)
            if t == "objects" and report.get("material") == "deformable":
                result["deformation_probe"] = deformable_probe(report)
            rows[t, e][item] = dict(result, report=relative.as_posix(), protocol_sha256=report["protocol_sha256"],
                                     report_sha256=hashlib.sha256(raw).hexdigest())
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    cohorts = []
    for (t, e), group in groups.items():
        seen = rows[t, e]
        cohorts.append({"track": t, "engine": e, "engine_version": group["version"], **aggregate(seen, len(group["protocols"]), t),
                        "missing_ids": [i for i in group["protocols"] if i not in seen], "reports": seen})
    return {"schema": "v2e.robosimready-suite/1", "manifest_sha256": jsonio.canonical_sha256(manifest), "cohorts": cohorts}
