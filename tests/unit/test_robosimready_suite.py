# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest

from openbeam_v2e import cli
from openbeam_v2e.schema import jsonio
from openbeam_v2e.score import score_run
from openbeam_v2e.score.robosimready_suite import REPLAY, demo_outcome, score_robosimready_suite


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


def test_demo_gripper_diagnostics_distinguish_missed_grasp_from_measured_zero():
    replay = {
        "contact_points": {"pass": False, "grasp_hit": False},
        "free_space": {"pass": False, "first_contact_step": 0, "contact_steps": 3, "max_contact_force_n": 1.5},
        "replay_outcome": {"pass": False, "flange_rise_m": .08, "object_rise_m": -.002,
                           "mean_pad_force_n": 0, "rose_with_gripper": False, "relation_ok": True},
    }
    report = {"status": "scored", "passed": False, "dynamic": {"tasks": {
        "replay": replay, "verdict": dict.fromkeys(REPLAY, False), "passed": False}}}
    outcome = demo_outcome(report)
    diagnostic = outcome["replay_diagnostics"]
    assert diagnostic["grasp_hit"] is False and diagnostic["position_error_m"] is None
    assert diagnostic["first_contact_step"] == 0 and diagnostic["mean_pad_force_n"] == 0
    assert diagnostic["object_rise_m"] == -.002 and diagnostic["relation_ok"] is True
    assert outcome["measurements"]["replay_passed"] is False
    for section, key, invalid in (("replay_outcome", "mean_pad_force_n", -3),
                                  ("contact_points", "position_error_m", float("nan")),
                                  ("free_space", "contact_steps", True),
                                  ("contact_points", "grasp_hit", 0)):
        replay[section][key] = invalid
        with pytest.raises(ValueError, match=key):
            demo_outcome(report)
        del replay[section][key]


def test_archived_demo_submission_may_contain_its_own_report(release, tmp_path):
    root = tmp_path / "reports"
    parent = root / "demos-1"
    write(parent / "report.json", dict(header(release, "demos", "demos-1"), status="no_scene", passed=False))
    write(parent / "demo-evidence.json", {})
    write(parent / "submission" / "analysis" / "report.json", {"asset_author_notes": "preflight"})
    result = score_robosimready_suite(root, benchmark_checkout=release[0], track="demos", engine="mujoco")
    assert result["cohorts"][0]["reported_items"] == 1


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


@pytest.fixture
def public_objects(release, monkeypatch, tmp_path):
    """Use two small reference shapes under a test-only catalog trust root."""
    from openbeam_v2e.score import robosimready_suite

    checkout, manifest = release
    base = checkout / "data/benchmark"
    checks = jsonio.load(base / "CHECKSUMS.json")
    data = tmp_path / "references"
    references = {}
    for item, rigid in (("objects-1", True), ("objects-2", False)):
        key = f"objects/{item}/groundtruth"
        mesh_hash = hashlib.sha256(item.encode()).hexdigest()
        checks[f"{key}/surface.obj"] = mesh_hash
        shape = {"mesh" if rigid else "file": "groundtruth/surface.obj", "sha256": mesh_hash}
        ref = {"case_id": item, "size": {}}
        if rigid:
            ref["size"].update(material="rigid", shape=shape, grasp={"eligible": True})
        else:
            ref["shape"] = shape
        checks[f"{key}/reference.json"] = write(data / "benchmark" / key / "reference.json", ref)
        references[item] = jsonio.canonical_sha256(ref)
    for engine in manifest["engines"]:
        key = f"frozen/objects/{engine}.json"
        frozen = jsonio.load(base / key)
        for item, protocol in frozen["protocols"].items():
            protocol["case_reference_sha256"] = references[item]
            manifest["frozen"][key]["protocols"][item] = jsonio.canonical_sha256(protocol)
        checks[key] = write(base / key, frozen)
        manifest["frozen"][key]["sha256"] = checks[key]
    digest = write(base / "CHECKSUMS.json", checks)
    manifest["checksums"]["sha256"] = digest
    write(base / "MANIFEST.json", manifest)
    monkeypatch.setattr(robosimready_suite, "PUBLIC_OBJECT_CHECKSUMS", digest)
    evaluator = {"common/report.py": hashlib.sha256(b"fixture source").hexdigest()}
    monkeypatch.setattr(robosimready_suite, "PUBLIC_OBJECT_EVALUATOR_SHA256", jsonio.canonical_sha256(evaluator))
    rigid = dict(header(release, "objects", "objects-1"), material="rigid", loadable=True,
                 evaluator_code_sha256=evaluator, submission_files={"scene.xml": hashlib.sha256(b"fixture MJCF").hexdigest()},
                 static={"sim_ready": False, "geometry": {"shape": {"status": "computed", "f_score": .8,
                                                                    "f_score_threshold_m": .005}}},
                 dynamic={"physics": {"valid": True}, "tasks": {"results": [
                     {"task_id": "object_3d_free_grasp_lift_release", "profile": "panda",
                      "kind": "grasp_lift_release", "status": "pass"}]}})
    soft = dict(header(release, "objects", "objects-2"), material="deformable", loadable=False, static={}, dynamic={},
                evaluator_code_sha256=evaluator, submission_files={}, admission_issues=["missing scene.xml"])
    return tmp_path / "reports", checkout, data, rigid, soft


def test_public_object_track_weights_and_cli_opt_in(public_objects, tmp_path):
    run, checkout, data, rigid, soft = public_objects
    write(run / "objects-1/report.json", rigid)
    write(run / "objects-2/report.json", soft)
    out = tmp_path / "score.json"
    assert cli.main(["score", str(run), "--profile", "robosimready-suite", "--benchmark-checkout", str(checkout),
                     "--benchmark-data", str(data), "--track", "objects", "--engine", "mujoco", "--out", str(out)]) == 0
    group, = jsonio.load(out)["cohorts"]
    score = group["public_object_track"]
    assert score["complete"]
    assert {k: v["score_0_100"] for k, v in score["categories"].items()} == {
        "geometry": 40., "dynamic": 25., "material": 0., "interaction": 100.}
    assert score["object_track_score_0_100"] == pytest.approx(50 + (40 + 25) / 6)
    assert score["references"]["objects-1"]["grasp_eligible"]
    assert not score["references"]["objects-2"]["grasp_eligible"]
    evidence = group["reports"]["objects-2"]["public_object_evidence"]
    assert evidence["submission_status"] == "explicit_empty_rejection"
    assert evidence["reported_submission_map_sha256"] == jsonio.canonical_sha256({})
    assert evidence["submission_bytes_verified"] is False
    regular = score_robosimready_suite(run, benchmark_checkout=checkout, track="objects", engine="mujoco")
    assert "public_object_track" not in regular["cohorts"][0]


def test_verify_present_object_assets_and_empty_submission(public_objects):
    run, checkout, data, rigid, soft = public_objects
    item = run / "objects-1"
    assets = item / "submission"
    assets.mkdir(parents=True)
    (assets / "scene.xml").write_bytes(b"fixture MJCF")
    # This file belongs to the generated asset and has no benchmark fields.
    write(assets / "report.json", {"origin": "generator"})
    rigid["submission_files"]["report.json"] = hashlib.sha256((assets / "report.json").read_bytes()).hexdigest()
    write(item / "report.json", rigid)
    write(run / "objects-2/report.json", soft)
    (run / "objects-2/submission").mkdir()

    def score():
        return score_robosimready_suite(run, benchmark_checkout=checkout, benchmark_data=data,
                                        track="objects", engine="mujoco")["cohorts"][0]

    cohort = score()
    assert len(cohort["reports"]) == 2
    for row in cohort["reports"].values():
        assert row["public_object_evidence"]["submission_bytes_verified"]
    (assets / "scene.xml").write_bytes(b"revised asset")
    with pytest.raises(ValueError, match="submitted asset files differ"):
        score()
    (assets / "scene.xml").write_bytes(b"fixture MJCF")
    (assets / "report.json").unlink()
    with pytest.raises(ValueError, match="submitted asset files differ"):
        score()


@pytest.mark.parametrize("failure", ("missing_report", "missing_shape", "skipped_grasp", "evaluator_error", "missing_probe",
                                     "wrong_source", "missing_source", "unreported_files", "missing_entrypoint"))
def test_incomplete_object_evidence_never_yields_a_track_score(public_objects, failure):
    run, checkout, data, rigid, soft = public_objects
    if failure == "missing_shape":
        rigid["static"]["geometry"]["shape"] = {"status": "not_measured", "reason": "reference_mesh_not_installed"}
    elif failure == "skipped_grasp":
        rigid["dynamic"]["tasks"] = {"status": "not_run", "reason": "explicit --skip-robots"}
    elif failure == "evaluator_error":
        soft.update(loadable=None, evaluation_error="simulator unavailable")
    elif failure == "missing_probe":
        soft.update(loadable=True, submission_files=rigid["submission_files"], static={"sim_ready": True, "geometry": rigid["static"]["geometry"]},
                    dynamic={"physics": {"valid": True, "status": "run"}})
    elif failure == "wrong_source":
        rigid["evaluator_code_sha256"] = {"common/report.py": "0" * 64}
    elif failure == "missing_source":
        del rigid["evaluator_code_sha256"]
    elif failure == "unreported_files":
        del soft["submission_files"]
    elif failure == "missing_entrypoint":
        rigid["submission_files"] = {"README.md": "0" * 64}
    write(run / "objects-1/report.json", rigid)
    if failure != "missing_report":
        write(run / "objects-2/report.json", soft)
    group, = score_robosimready_suite(run, benchmark_checkout=checkout, benchmark_data=data,
                                      track="objects", engine="mujoco")["cohorts"]
    track = group["public_object_track"]
    assert track["object_track_score_0_100"] is None and not track["complete"]
    assert any(v["unverified_ids"] for v in track["categories"].values())
    assert group["items_with_evaluator_error"] == int(failure == "evaluator_error")
    if failure == "wrong_source":
        evidence = group["reports"]["objects-1"]["public_object_evidence"]
        assert not evidence["evaluator_matches_release"] and evidence["submission_status"] == "reported"
        assert evidence["reported_submission_map_sha256"] == jsonio.canonical_sha256(rigid["submission_files"])
    if failure == "unreported_files":
        assert group["reports"]["objects-2"]["public_object_evidence"]["reported_submission_map_sha256"] is None


@pytest.mark.parametrize(("change", "error"), [("reference", "checksum mismatch"), ("material", "material disagrees"),
                                                ("threshold", "5 mm"), ("task", "grasp-lift-release")])
def test_object_track_rejects_unbound_measurements(public_objects, change, error):
    run, checkout, data, rigid, soft = public_objects
    if change == "reference":
        write(data / "benchmark/objects/objects-1/groundtruth/reference.json", {"case_id": "objects-1"})
    elif change == "material":
        rigid["material"] = "something else"
    elif change == "threshold":
        rigid["static"]["geometry"]["shape"]["f_score_threshold_m"] = .05
    else:
        rigid["dynamic"]["tasks"]["results"][0]["task_id"] = "unrelated"
    write(run / "objects-1/report.json", rigid)
    with pytest.raises(ValueError, match=error):
        score_robosimready_suite(run, benchmark_checkout=checkout, benchmark_data=data, track="objects", engine="mujoco")


@pytest.mark.parametrize(("physics", "credit"), [
    ({"status": "run", "valid": True, "deformation": {"status": "computed", "basis": "structural",
                                                       "deformable": False}}, 0.),
    ({"status": "run", "valid": True, "deformation": {"status": "computed", "basis": "contact_dent",
      "deformable": True, "peak_dent_m": .003, "contact_stiffness_N_per_m": None, "paired": {"reference": "no_contact", "contact_dent": {
          "status": "computed", "deformed": True, "contact_held": True, "commanded_indentation_m": .005,
          "threshold_m": .0025, "peak_dent_m": .003}}}}, 100.),
    ({"status": "run", "valid": True, "deformation": {"status": "inconclusive", "basis": "contact_dent",
      "deformable": None, "peak_dent_m": .003, "contact_stiffness_N_per_m": None, "paired": {"reference": "no_contact", "contact_dent": {
          "status": "computed", "deformed": True, "contact_held": False, "commanded_indentation_m": .005,
          "threshold_m": .0025, "peak_dent_m": .003}}}}, 0.),
    ({"status": "not_run", "valid": False, "reason": "object_longer_than_the_panda_workspace"}, 0.),
])
def test_material_fixed_population_distinguishes_probe_status(public_objects, physics, credit):
    run, checkout, data, rigid, soft = public_objects
    soft.update(loadable=True, submission_files=rigid["submission_files"], static={"sim_ready": physics["valid"], "geometry": rigid["static"]["geometry"]},
                dynamic={"physics": physics})
    if physics["status"] == "not_run":
        soft["dynamic"]["tasks"] = {"results": [{"task_id": "object_3d_free_grasp_lift_release", "profile": "panda",
                                    "status": "reconstruction_failure", "reason": physics["reason"]}]}
    write(run / "objects-1/report.json", rigid)
    write(run / "objects-2/report.json", soft)
    group, = score_robosimready_suite(run, benchmark_checkout=checkout, benchmark_data=data,
                                      track="objects", engine="mujoco")["cohorts"]
    assert group["public_object_track"]["categories"]["material"]["score_0_100"] == credit
    assert group["public_object_track"]["complete"]
    assert group["reports"]["objects-2"]["deformation_probe"]["deformable"] is physics.get("deformation", {}).get("deformable")

def test_panda_controls_and_failed_release_stages(public_objects):
    run, checkout, data, rigid, soft = public_objects
    task = rigid["dynamic"]["tasks"]["results"][0]
    task.update(status="task_failure", reason="failed release")
    measured = {"grasp_acquired": True, "target_lift_m": .1, "final_gap_m": .00005,
                "final_residual_force_N": .027, "bilateral_hold_fraction": 1.0,
                "tool_contact_steps": 20, "material_slip_m": None}
    metrics = [{"measurement": key, "value": measured[key], "required": True, "stage": "release",
                "status": "fail", "unit": unit} for key, unit in (("final_gap_m", "m"), ("final_residual_force_N", "N"))]
    task["controls"] = {"normal": {"measurements": measured, "score": {"control": "normal", "status": "fail", "metrics": metrics}},
                        "no_close": {"measurements": {"grasp_acquired": False, "target_lift_m": 0.}}}
    write(run / "objects-1/report.json", rigid)
    write(run / "objects-2/report.json", soft)
    group, = score_robosimready_suite(run, benchmark_checkout=checkout, benchmark_data=data, track="objects", engine="mujoco")["cohorts"]
    assert group["panda_grasps"] == {"reported_tasks": 1, "task_status_counts": {"task_failure": 1},
                                    "with_normal_measurements": 1, "acquisition_measured": 1, "acquired": 1,
                                    "normal_failed_stage_counts": {"release": 1}, "pre_execution_failure_counts": {}}
    record = group["reports"]["objects-1"]["panda_grasp"]
    assert record["controls"]["normal"]["measurements"] == measured
    assert record["controls"]["no_close"]["measurements"]["grasp_acquired"] is False
    assert "no_contact" not in record["controls"]
    assert group["public_object_track"]["categories"]["interaction"]["score_0_100"] == 0.
    del task["controls"]
    task.update(status="executor_inconclusive", reason="no valid robot path")
    write(run / "objects-1/report.json", rigid)
    group, = score_robosimready_suite(run, benchmark_checkout=checkout, benchmark_data=data, track="objects", engine="mujoco")["cohorts"]
    assert group["panda_grasps"]["acquisition_measured"] == group["panda_grasps"]["with_normal_measurements"] == 0
    assert group["reports"]["objects-1"]["panda_grasp"] == {"status": "executor_inconclusive", "reason": "no valid robot path", "controls": {}}
    assert group["public_object_track"]["categories"]["interaction"]["score_0_100"] == 0.


@pytest.mark.parametrize(("status", "reason", "gate", "width"), [
    ("task_failure", "object_wider_than_gripper: 0.240 m at the grasp point, opening 0.080 m",
     "object_wider_than_gripper", .2397592747),
    ("executor_inconclusive", "no valid robot path: IK unavailable at t=10.625: 1.44e-02 m",
     "no_valid_robot_path", None),
])
def test_panda_pre_execution_reasons_use_exact_setup_without_imputing_contact(public_objects, status, reason, gate, width):
    run, checkout, _, rigid, _ = public_objects
    task = rigid["dynamic"]["tasks"]["results"][0]
    task.update(status=status, reason=reason, settle={"settle_reached_still": True, "settle_s_used": 3.36})
    if width is not None:
        task["pinch_width_m"] = width
    write(run / "objects-1/report.json", rigid)
    group, = score_robosimready_suite(run, benchmark_checkout=checkout, track="objects", engine="mujoco")["cohorts"]
    grasp = group["reports"]["objects-1"]["panda_grasp"]
    expected = task["settle"].copy()
    if width is not None:
        expected["pinch_width_m"] = width
    assert grasp["workcell_setup"] == expected
    assert grasp["controls"] == {} and grasp["pre_execution_failure"] == gate
    assert group["panda_grasps"]["pre_execution_failure_counts"] == {gate: 1}
    assert group["panda_grasps"]["with_normal_measurements"] == 0


@pytest.mark.parametrize(("unit", "raw", "scored"), [("mm", .05, .05), ("m", .05, .06), ("m", False, 0.)])
def test_panda_control_rejects_inconsistent_recordings(public_objects, unit, raw, scored):
    run, checkout, _, rigid, _ = public_objects
    task = rigid["dynamic"]["tasks"]["results"][0]
    task["controls"] = {"normal": {"measurements": {"target_lift_m": raw}, "score": {"metrics": [
        {"measurement": "target_lift_m", "value": scored, "unit": unit, "status": "reported"}]}}}
    write(run / "objects-1/report.json", rigid)
    with pytest.raises(ValueError, match="Panda grasp"):
        score_robosimready_suite(run, benchmark_checkout=checkout, track="objects", engine="mujoco")


def test_panda_rejects_fractional_contact_step_count(public_objects):
    run, checkout, _, rigid, _ = public_objects
    task = rigid["dynamic"]["tasks"]["results"][0]
    task["controls"] = {"normal": {"measurements": {"tool_contact_steps": .5}}}
    write(run / "objects-1/report.json", rigid)
    with pytest.raises(ValueError, match="tool_contact_steps"):
        score_robosimready_suite(run, benchmark_checkout=checkout, track="objects", engine="mujoco")
