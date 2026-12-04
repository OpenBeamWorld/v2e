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
from .robosimready_demos import public_demo_item, public_demo_score, replay_diagnostics
from .robosimready_files import submission_inventory
from .robosimready_grasp import GRASP_TASK, grasp_summary, object_grasp
from .robosimready_scenes import public_scene_measures, public_scene_score


ITEM = {"objects": "case_id", "scenes": "scene_id", "demos": "episode"}
TASK_STATUSES = ("pass", "reconstruction_failure", "task_failure", "executor_inconclusive", "no_reachable_placement",
                 "no_collision_free_path", "evaluator_error", "evaluation_evidence_insufficient")
REPLAY = ("contact_points", "free_space", "replay_outcome")
# Table S5 describes this release. Its checksum catalog pins the item references and both engines' protocols.
PUBLIC_OBJECT_CHECKSUMS = "675be8c91c852e26570f5cb7b4ae09dcb91d6bf7342f4d0cf56076a09d3353a7"
PUBLIC_MANIFEST_SHA256 = "7988cf29baf1aa56d3fdae567667f399e0580c29af647beaa27425f1ff1d4949"
# Canonical JSON of {relative .py path: SHA-256 of Git blob bytes} for all 85 files
# in src/robosimready/evaluation at 7f2aa14, the shared object report_header on both engines.
PUBLIC_OBJECT_EVALUATOR_SHA256 = "211b675ddf281a29e0c820b5069104b5f2a79bc89d6df820335c65ba938f5a3e"


def require(condition, text):
    if not condition:
        raise ValueError(text)


def pinned_json(path, expected):
    raw = path.read_bytes()
    # Git may have checked the release's LF text out with CRLF on Windows.
    digests = {hashlib.sha256(data).hexdigest() for data in (raw, raw.replace(b"\r\n", b"\n"))}
    require(expected in digests, f"release file checksum mismatch: {path.name}")
    return jsonio.loads(raw.decode("utf-8"))


def object_references(data, ids, checks):
    root = (Path(data) / "benchmark").resolve()
    references = {}
    for item in ids:
        key = f"objects/{item}/groundtruth/reference.json"
        path = (root / key).resolve()
        require(path.is_relative_to(root) and key in checks, f"unknown object reference {key}")
        require(path.is_file(), f"missing benchmark reference {key}")
        ref = pinned_json(path, checks[key])
        require(ref["case_id"] == item, f"reference item mismatch for {item}")
        size = ref["size"]
        rigid = size.get("material") == "rigid"
        grasp = size["grasp"]["eligible"] if rigid else False
        require(type(grasp) is bool, f"invalid grasp eligibility for {item}")
        shape = size.get("shape") if rigid else ref.get("shape")
        if shape:
            asset = shape["mesh" if rigid else "file"]
            require(checks.get(f"objects/{item}/{asset}") == shape["sha256"], f"unbound shape reference for {item}")
        references[item] = {"material": "rigid" if rigid else "deformable", "grasp_eligible": grasp,
                            "shape_sha256": shape["sha256"] if shape else None, "reference_file_sha256": checks[key],
                            "case_reference_sha256": jsonio.canonical_sha256(ref)}
    return references


def catalog(checkout, track_filter, engine_filter, object_data=None):
    folder = Path(checkout) / "data" / "benchmark"
    manifest = jsonio.load(folder / "MANIFEST.json")
    require(manifest.get("benchmark") == "robosimready", "expected RoboSimReady benchmark manifest")
    engines, tracks = manifest["engines"], manifest["item_ids"]
    require(set(tracks) == set(ITEM) and all(isinstance(e, str) and re.fullmatch("[a-z][a-z0-9_-]*", e) and isinstance(v, str)
            for e, v in engines.items()) and engines, "invalid benchmark track/engine manifest")
    require(track_filter is None or track_filter in tracks, f"unknown benchmark track {track_filter!r}")
    require(engine_filter is None or engine_filter in engines, f"unknown benchmark engine {engine_filter!r}")
    checks = pinned_json(folder / "CHECKSUMS.json", manifest["checksums"]["sha256"])
    public_release = jsonio.canonical_sha256(manifest) == PUBLIC_MANIFEST_SHA256
    references = None
    if object_data is not None:
        require(track_filter in (None, "objects"), "public object scoring requires the objects track")
        require(manifest["checksums"]["sha256"] == PUBLIC_OBJECT_CHECKSUMS,
                "public object scoring requires the checksum catalog of the Table S5 release")
        references = object_references(object_data, tracks["objects"], checks)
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
                if track == "objects" and references is not None:
                    require(protocol.get("case_reference_sha256") == references[item]["case_reference_sha256"],
                            f"frozen object reference mismatch for {item}")
                hashes[item] = h
            groups[track, engine] = {"version": version, "protocols": hashes}
            if public_release and track == "scenes":
                groups[track, engine]["room_protocols"] = frozen["protocols"]
                groups[track, engine]["type_references"] = {
                    i: checks[f"scenes/{i}/groundtruth/object_dynamics.json"] for i in ids}
            if public_release and track == "demos":
                groups[track, engine]["public_demos"] = True
            if track == "objects" and references is not None:
                groups[track, engine]["references"] = references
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
        result["replay_diagnostics"] = replay_diagnostics(tasks["replay"])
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
        result["panda_grasps"] = grasp_summary([row["panda_grasp"] for row in rows.values() if "panda_grasp" in row])
        probes = [row["deformation_probe"] for row in rows.values() if "deformation_probe" in row]
        verdicts = [probe["deformable"] for probe in probes if probe["deformable"] is not None]
        result["deformation_probes"] = {
            "reported_deformable_objects": len(probes),
            "status_counts": dict(Counter(probe["status"] for probe in probes)),
            "soft_objects": sum(verdicts), "measured_verdicts": len(verdicts),
            "soft_per_measured": sum(verdicts) / len(verdicts) if verdicts else None}
    return result


def reported_file_hashes(report, key):
    files = report.get(key)
    if files is None:
        return None
    require(isinstance(files, dict) and all(isinstance(name, str) and name and not name.startswith("/")
            and "\\" not in name and not any(part in ("", ".", "..") for part in name.split("/"))
            and isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) for name, value in files.items()),
            f"invalid {key} file hash manifest")
    return jsonio.canonical_sha256(files)


def report_identity(report, report_dir):
    code = reported_file_hashes(report, "evaluator_code_sha256")
    submission = reported_file_hashes(report, "submission_files")
    files = report.get("submission_files") or {}
    actual = submission_inventory(report_dir)
    verified = actual is not None and submission is not None
    if verified:
        require(actual == files, "submitted asset files differ from the evaluator report")
    entrypoint = "scene.xml" if report["engine"] == "mujoco" else "scene.usda"
    error = report.get("error")
    issues = report.get("admission_issues")
    rejected = (report.get("loadable") is False and not report.get("evaluation_error") and
                ((isinstance(error, str) and bool(error.strip())) or
                 (isinstance(issues, list) and any(isinstance(v, str) and v.strip() for v in issues))))
    if submission is None:
        status = "unreported"
    elif not files:
        status = "explicit_empty_rejection" if rejected else "unconfirmed_empty"
    elif entrypoint in files or rejected:
        status = "reported"
    else:
        status = "missing_entrypoint"
    return {"evaluator_file_map_sha256": code, "evaluator_files": len(report.get("evaluator_code_sha256") or {}),
            "evaluator_matches_release": code == PUBLIC_OBJECT_EVALUATOR_SHA256,
            "reported_submission_map_sha256": submission, "reported_submission_files": len(files) if submission else None,
            "reported_entrypoint_sha256": files.get(entrypoint), "submission_status": status, "submission_bytes_verified": verified}


def public_object_measures(report, row, reference):
    """Measure only eligible categories. A completed rejection earns zero; an unmeasured category stays unknown."""
    loaded = row["measurements"]["loadable"]
    values = {"dynamic": None}
    if reference["shape_sha256"]:
        values["geometry"] = None
    if reference["material"] == "deformable":
        values["material"] = None
    if reference["grasp_eligible"]:
        values["interaction"] = None
    if "material" in report or not row["evaluator_error"]:
        require(report.get("material") == reference["material"], "report material disagrees with the object reference")
    identity = row["public_object_evidence"]
    if (row["evaluator_error"] or not identity["evaluator_matches_release"] or
            identity["submission_status"] not in ("reported", "explicit_empty_rejection")):
        return values
    if loaded is False:
        require(row["measurements"]["physics_valid"] is not True and not (row.get("tasks") or {}).get("counts", {}).get("pass"),
                "unloadable object has successful physics or interaction evidence")
        return dict.fromkeys(values, 0.)

    valid = row["measurements"]["physics_valid"]
    if valid is not None:
        values["dynamic"] = (int(valid) + int(row["measurements"]["sim_ready"])) / 2
    if "geometry" in values:
        shape = report["static"].get("geometry", {}).get("shape", {})
        if shape.get("status") == "computed":
            score = shape.get("f_score")
            require(shape.get("f_score_threshold_m") == .005, "public object geometry requires F-score at 5 mm")
            require(type(score) in (float, int) and math.isfinite(score) and 0 <= score <= 1,
                    "invalid object surface F-score")
            values["geometry"] = score
            if "shape" in report.get("summary", {}):
                check_summary(report["summary"]["shape"], {"f_score": score}, "object geometry")
    if "interaction" in values:
        tasks = report["dynamic"].get("tasks", {})
        results = tasks.get("results", [])
        if results:
            require(len(results) == 1 and results[0].get("task_id") == GRASP_TASK
                    and results[0].get("profile") == "panda" and results[0].get("kind") == "grasp_lift_release",
                    "expected the official Panda grasp-lift-release task for this object")
            status = results[0]["status"]
            if status not in ("evaluator_error", "evaluation_evidence_insufficient"):
                values["interaction"] = float(status == "pass")
    if "material" in values:
        probe = row["deformation_probe"]
        physics = report["dynamic"].get("physics", {})
        if probe.get("basis") == "structural":
            require(probe["deformable"] is False, "a structurally rigid object cannot pass the softness probe")
            values["material"] = 0.
        elif probe.get("basis") == "contact_dent":
            dent = physics["deformation"]["paired"]["contact_dent"]
            required = ("commanded_indentation_m", "threshold_m", "peak_dent_m", "contact_held")
            if all(dent.get(k) is not None for k in required):
                require(dent["commanded_indentation_m"] == .005 and dent["threshold_m"] == .0025,
                        "public object softness requires the frozen 5 mm command and 2.5 mm threshold")
                require(type(dent["contact_held"]) is bool and dent["deformed"] == (dent["peak_dent_m"] >= .0025),
                        "softness verdict disagrees with the measured probe indentation")
                values["material"] = float(probe["deformable"] is True)
        elif valid is False and (physics.get("timed_out") is True or physics.get("arena_exhausted") is True):
            values["material"] = 0.
        elif physics.get("status") == "not_run" and valid is False and physics.get("reason"):
            failures = report["dynamic"].get("tasks", {}).get("results", [])
            if failures and all(r["status"] == "reconstruction_failure" and r.get("reason") == physics["reason"]
                                for r in failures):
                values["material"] = 0.
    return values


def public_object_score(rows, references):
    populations = {"geometry": [i for i, r in references.items() if r["shape_sha256"]], "dynamic": list(references),
                   "material": [i for i, r in references.items() if r["material"] == "deformable"],
                   "interaction": [i for i, r in references.items() if r["grasp_eligible"]]}
    categories = {}
    for name, ids in populations.items():
        missing = [i for i in ids if i not in rows or rows[i]["public_object_measures"][name] is None]
        points = math.fsum(rows[i]["public_object_measures"][name] for i in ids if i not in missing)
        categories[name] = {"eligible_items": len(ids), "verified_items": len(ids) - len(missing), "unverified_ids": missing,
                            "confirmed_points": points, "score_0_100": 100 * points / len(ids) if ids and not missing else None}
    complete = all(c["score_0_100"] is not None for c in categories.values())
    subscore = None
    if complete:
        other = math.fsum(categories[k]["score_0_100"] for k in ("geometry", "dynamic", "material")) / 3
        subscore = (categories["interaction"]["score_0_100"] + other) / 2
    return {"complete": complete, "categories": categories, "object_track_score_0_100": subscore,
            "reference_checksum_catalog_sha256": PUBLIC_OBJECT_CHECKSUMS,
            "required_evaluator_file_map_sha256": PUBLIC_OBJECT_EVALUATOR_SHA256, "references": references}


def public_composites(cohorts):
    """Average complete public track scores within the same engine and supplied cohort."""
    fields = {"scenes": ("public_scene_track", "scene_track_score_0_100"),
              "objects": ("public_object_track", "object_track_score_0_100"),
              "demos": ("public_demo_track", "demo_track_score_0_100")}
    engines = {}
    for cohort in cohorts:
        track = cohort["track"]
        section, metric = fields[track]
        scores = engines.setdefault(cohort["engine"], {})
        scores[track] = cohort.get(section, {}).get(metric)
    results = {}
    for engine, scores in engines.items():
        if scores.keys() == fields.keys():
            complete = all(value is not None for value in scores.values())
            results[engine] = {"complete": complete, "track_scores_0_100": scores,
                               "overall_score_0_100": math.fsum(scores.values()) / 3 if complete else None,
                               "rank_verified": False, "generation_provenance_verified": False}
    return results


def score_robosimready_suite(run, *, benchmark_checkout, track=None, engine=None, benchmark_data=None):
    """Compare official, unmodified report cohorts without executing benchmark or submission code."""
    root = Path(run).resolve()
    require(root.is_dir(), "robosimready-suite requires a directory of official report.json files")
    groups, manifest = catalog(benchmark_checkout, track, engine, benchmark_data)
    rows = {key: {} for key in groups}
    for path in sorted(root.rglob("report.json")):
        require(path.resolve().is_relative_to(root), "official report path escapes supplied directory")
        # The asset may itself include files named report.json.
        if any(p.name == "submission" and ((root / p.parent / "report.json").is_file()
                                           or (root / p.parent / "demo-evidence.json").is_file())
               for p in path.relative_to(root).parents):
            continue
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
            if t == "objects" and not report.get("evaluation_error"):
                grasp = object_grasp(report)
                if grasp is not None:
                    result["panda_grasp"] = grasp
            if t == "objects" and report.get("material") == "deformable":
                result["deformation_probe"] = deformable_probe(report)
            report_hash = hashlib.sha256(raw).hexdigest()
            if "references" in group:
                result["public_object_evidence"] = report_identity(report, path.parent)
                result["public_object_measures"] = public_object_measures(report, result, group["references"][item])
            if "room_protocols" in group:
                result["public_scene_evidence"] = report_identity(report, path.parent)
                result["public_scene_measures"] = public_scene_measures(
                    report, result, group["room_protocols"][item], group["type_references"][item])
            if group.get("public_demos"):
                result.update(public_demo_item(report, result, report_path=path, report_sha256=report_hash))
            rows[t, e][item] = dict(result, report=relative.as_posix(), protocol_sha256=report["protocol_sha256"],
                                     report_sha256=report_hash)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    cohorts = []
    for (t, e), group in groups.items():
        seen = rows[t, e]
        cohorts.append({"track": t, "engine": e, "engine_version": group["version"], **aggregate(seen, len(group["protocols"]), t),
                        "missing_ids": [i for i in group["protocols"] if i not in seen], "reports": seen})
        if "references" in group:
            cohorts[-1]["public_object_track"] = public_object_score(seen, group["references"])
        if "room_protocols" in group:
            cohorts[-1]["public_scene_track"] = public_scene_score(seen, group["protocols"])
        if group.get("public_demos"):
            cohorts[-1]["public_demo_track"] = public_demo_score(seen, group["protocols"])
    manifest_hash = jsonio.canonical_sha256(manifest)
    result = {"schema": "v2e.robosimready-suite/1", "manifest_sha256": manifest_hash, "cohorts": cohorts}
    if track is None and benchmark_data is not None and manifest_hash == PUBLIC_MANIFEST_SHA256:
        result["public_composites"] = public_composites(cohorts)
    return result
