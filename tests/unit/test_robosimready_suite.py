# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest

from openbeam_v2e import cli
from openbeam_v2e.schema import jsonio
from openbeam_v2e.score import score_run
from openbeam_v2e.score.robosimready_suite import REPLAY, score_robosimready_suite


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    path.write_bytes(raw.replace(b"\n", b"\r\n"))
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "release"
    base = root / "data/benchmark"
    names = {t: [t + "-1", t + "-2"] for t in ("objects", "scenes", "demos")}
    versions = {"isaac": "6.2.0", "mujoco": "4.0.0"}
    manifest = {"benchmark": "robosimready", "items": {t: len(v) for t, v in names.items()},
                "item_ids": names, "engines": versions, "frozen": {}}
    checks = {}
    for engine, version in versions.items():
        for track, ids in names.items():
            key = f"frozen/{track}/{engine}.json"
            label = {"objects": "case_id", "scenes": "scene_id", "demos": "episode"}[track]
            protocols = {i: {label: {"id": i} if track == "demos" else i, "material": "tissu élastique"} for i in ids}
            hashes = {i: jsonio.canonical_sha256(v) for i, v in protocols.items()}
            checks[key] = write(base / key, {"track": track, "engine": engine, "engine_version": version, "protocols": protocols})
            manifest["frozen"][key] = {"sha256": checks[key], "protocols": hashes}
    manifest["checksums"] = {"file": "CHECKSUMS.json", "sha256": write(base / "CHECKSUMS.json", checks)}
    write(base / "MANIFEST.json", manifest)
    return root, manifest


def header(release, track, item, engine="mujoco"):
    m = release[1]
    return {"track": track, "engine": engine, "engine_version": m["engines"][engine],
            {"objects": "case_id", "scenes": "scene_id", "demos": "episode"}[track]: item,
            "protocol_sha256": m["frozen"][f"frozen/{track}/{engine}.json"]["protocols"][item]}


def object_report(release):
    return dict(header(release, "objects", "objects-1"), loadable=True, material="deformable",
                static={"sim_ready": False, "geometry": {"mean_relative_size_error": .5}},
                dynamic={"physics": {"valid": False}, "tasks": {"results": [
                    {"task_id": "grasp", "profile": "panda", "status": "reconstruction_failure"},
                    {"task_id": "stretch", "profile": "panda", "status": "pass"}]}})


def test_independent_engine_track_coverage_and_observed_task_denominators(release, tmp_path):
    run = tmp_path / "reports"
    write(run / "objects-1/report.json", object_report(release))
    error = dict(header(release, "objects", "objects-2"), evaluation_error="container unavailable", loadable=None,
                 static={}, dynamic={})
    write(run / "objects-2/report.json", error)
    scored = dict(header(release, "demos", "demos-1", "isaac"), status="scored", passed=False, static={})
    checks = {k: k != "free_space" for k in REPLAY}
    scored["dynamic"] = {"tasks": {"replay": {k: {"pass": v} for k, v in checks.items()}, "verdict": checks, "passed": False}}
    write(run / "demos-1/report.json", scored)
    write(run / "scenes-1/report.json", dict(header(release, "scenes", "scenes-1"), loadable=False, static={}, dynamic={
        "tasks":{"results":[{"task_id":"push", "profile":"humanoid","status":"reconstruction_failure"}]}}))
    result = score_run(run, profile="robosimready-suite", benchmark_checkout=release[0])
    assert result["schema"] == "v2e.robosimready-suite/1"
    assert "score" not in result
    groups = {(r["track"],r["engine"]): r for r in result["cohorts"]}
    assert len(groups) == 6
    o = groups["objects","mujoco"]
    assert (o["manifest_items"], o["reported_items"], o["items_with_evaluator_error"],
            o["items_with_reconstruction_failure"]) == (2,2,1,1)
    assert o["measurements"]["sim_ready"]["measured_items"] == 1
    assert o["static_geometry"]["mean_relative_size_error"] == {"mean":.5, "measured_items":1}
    assert o["reported_task_rows"]["end_to_end_success_rate"] == .5
    assert o["reported_task_rows"]["conditional_success_rate"] == 1.
    missing = groups["objects","isaac"]
    assert missing["report_coverage"] == 0 and missing["missing_ids"] == ["objects-1", "objects-2"]
    assert missing["measurements"]["sim_ready"]["positive_per_measured"] is None
    assert groups["demos","isaac"]["reports"]["demos-1"]["replay_checks"] == checks
    assert groups["scenes","mujoco"]["outcomes"] == {"unloadable":1}


@pytest.mark.parametrize(("mutation", "message"), [
    (lambda r: r.update(engine_version="3.3"), "engine_version"),
    (lambda r: r.update(protocol_sha256="0"*64), "protocol_sha256"),
    (lambda r: r.update(case_id="objects-2"), "path disagrees"),
    (lambda r: r.update(summary={"sim_ready": True}), "summary disagrees"),
    (lambda r: r["dynamic"]["tasks"]["results"].append(r["dynamic"]["tasks"]["results"][0]), "duplicate task"),
    (lambda r: r["dynamic"]["tasks"].update(summary={"task_denominator": 4}), "summary disagrees"),
])
def test_stale_and_inconsistent_reports_fail_ingestion(release,tmp_path,mutation,message):
    report = object_report(release)
    mutation(report)
    run = tmp_path / "reports"
    write(run / "objects-1/report.json", report)
    with pytest.raises(ValueError, match=message):
        score_robosimready_suite(run, benchmark_checkout=release[0], engine="mujoco", track="objects")


def test_duplicate_cohort_item_and_changed_release_are_rejected(release,tmp_path):
    run = tmp_path / "reports"
    for d in ("a","b"):
        write(run / d / "report.json", object_report(release))
    with pytest.raises(ValueError, match="duplicate report"):
        score_robosimready_suite(run, benchmark_checkout=release[0])
    (release[0] / "data/benchmark/frozen/objects/mujoco.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="checksum mismatch"):
        score_robosimready_suite(run, benchmark_checkout=release[0])


def test_cli_filter_and_non_scene_demo(release,tmp_path):
    run = tmp_path / "reports"
    write(run / "demos-1/report.json", dict(header(release, "demos", "demos-1"), status="no_scene", passed=False))
    out = tmp_path / "comparison.json"
    assert cli.main(["score",str(run),"--profile","robosimready-suite","--benchmark-checkout",str(release[0]),
                     "--engine","mujoco","--track","demos","--out",str(out)]) == 0
    group, = jsonio.load(out)["cohorts"]
    assert (group["manifest_items"], group["reported_items"], group["missing_items"]) == (2,1,1)
    assert group["items_with_reconstruction_failure"] == 1
    assert group["measurements"]["replay_passed"]["positive_per_measured"] == 0.


@pytest.mark.parametrize(("held", "deformed", "verdict"), [(True, True, True), (True, False, False), (False, True, None)])
def test_deformation_uses_paired_probe_and_preserves_lost_contact(release, tmp_path, held, deformed, verdict):
    run = tmp_path / "reports"
    report = object_report(release)
    status = "computed" if held else "inconclusive"
    dent = {"status": "computed", "deformed": deformed, "contact_held": held, "peak_dent_m": .004,
            "hold_contact_fraction": 1. if held else .1, "hold_force_N": .03, "contact_stiffness_N_per_m": None}
    report["dynamic"]["physics"]["deformation"] = {
        "status": status, "basis": "contact_dent", "deformable": verdict, "peak_dent_m": .004,
        "contact_stiffness_N_per_m": None, "paired": {"reference": "no_contact", "contact_dent": dent}}
    write(run / "objects-1/report.json", report)
    unavailable = dict(header(release, "objects", "objects-2"), material="deformable", loadable=False,
                       static={}, dynamic={})
    write(run / "objects-2/report.json", unavailable)
    cohort, = score_robosimready_suite(run, benchmark_checkout=release[0], track="objects", engine="mujoco")["cohorts"]
    assert cohort["deformation_probes"] == {
        "reported_deformable_objects": 2, "status_counts": {status: 1, "unavailable": 1},
        "soft_objects": int(verdict is True), "measured_verdicts": int(held),
        "soft_per_measured": float(deformed) if held else None}
    probe = cohort["reports"]["objects-1"]["deformation_probe"]
    assert probe["peak_dent_m"] == .004 and probe["hold_force_N"] == .03
    assert "contact_stiffness_N_per_m" not in probe
    report["summary"] = {"deformable": True if verdict is None else not verdict}
    write(run / "objects-1/report.json", report)
    with pytest.raises(ValueError, match="deformation summary disagrees"):
        score_robosimready_suite(run, benchmark_checkout=release[0], track="objects", engine="mujoco")
