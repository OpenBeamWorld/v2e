# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0

import hashlib

import pytest

from openbeam_v2e.schema import jsonio
from openbeam_v2e.score.robosimready_demos import PUBLIC_DEMO_SOURCE_SHA256, public_demo_item, public_demo_score
from openbeam_v2e.score.robosimready_suite import REPLAY, demo_outcome


def example(tmp_path, *, status="scored", passes=True, episode="sample"):
    folder = tmp_path / episode
    submission = folder / "submission"
    submission.mkdir(parents=True)
    hashes = {}
    if status != "no_scene":
        for name, raw in (("scene.xml", b"<mujoco/>"), ("objects.json", b"{}")):
            (submission / name).write_bytes(raw)
            hashes[name] = hashlib.sha256(raw).hexdigest()
    ext1 = {k: {"frames": 1, "ssim": .2} for k in ("scene", "moved", "target")}
    ext2 = {k: {"frames": 3, "ssim": .6} for k in ext1}
    avg = {"frames": 4, "ssim": .5}
    given = {"views": ["ext1", "ext2"], "by_view": {"ext1": ext1, "ext2": ext2},
             "scene": avg.copy(), "object": {"moved": avg.copy(), "target": avg.copy()}}
    report = {"episode": episode, "engine": "mujoco", "protocol_sha256": "d"*64, "status": status,
              "static": {"held_out": {"view": "wrist", "frames": 2, "ssim": .8}, "given_views": given}}
    if status == "no_scene":
        report["error"] = "no scene.xml"
    passed = passes and status == "scored"
    path = folder / "report.json"
    jsonio.dump(report, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = {"schema": "v2e.robosimready-demo-evidence/1", "cohort": "test", "episode": episode,
               "engine": "mujoco", "protocol_sha256": report["protocol_sha256"], "report_sha256": digest,
               "evaluator_source_sha256": PUBLIC_DEMO_SOURCE_SHA256, "submission_map_sha256": jsonio.canonical_sha256(hashes)}
    jsonio.dump(receipt, folder / "demo-evidence.json")
    row = {"reconstruction_failure": status in ("no_scene", "rejected"), "evaluator_error": status == "evaluator_error",
           "measurements": {"replay_passed": passed}}
    return report, row, path


def score(report, row, path, *, freeze=False):
    if freeze:
        jsonio.dump(report, path)
        receipt = jsonio.load(path.parent / "demo-evidence.json")
        receipt["report_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        jsonio.dump(receipt, path.parent / "demo-evidence.json")
    return public_demo_item(report, row, report_path=path, report_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_per_episode_then_equal_components_and_half_replay(tmp_path):
    good = score(*example(tmp_path, episode="good"))
    blank = score(*example(tmp_path, status="no_scene", episode="blank"))
    rows = {"good": good, "blank": blank}
    result = public_demo_score(rows, rows)
    assert result["complete"] and result["interaction_0_100"] == 50.
    assert result["appearance_0_100"] == pytest.approx(28.75)
    assert result["demo_track_score_0_100"] == pytest.approx(39.375)
    assert blank["public_demo_evidence"]["submission_files"] == 0
    unequal = public_demo_score(rows, [*rows, "absent"])
    assert unequal["demo_track_score_0_100"] is None
    assert unequal["components"]["given_scene"]["unverified_ids"] == ["absent"]


@pytest.mark.parametrize("change, reason", [
    ("absent", "missing_receipt"), ("source", "mismatched_evaluator_source_sha256"),
    ("report", "mismatched_report_sha256"), ("bytes", "mismatched_submission"),
    ("engine", "mismatched_engine"), ("protocol", "mismatched_protocol_sha256"),
    ("episode", "mismatched_episode"), ("remove_submitted_directory", "missing_submission_directory")])
def test_unbound_source_never_supplies_credit(tmp_path, change, reason):
    report, row, path = example(tmp_path)
    file = path.parent / "demo-evidence.json"
    if change == "absent":
        file.unlink()
    elif change == "bytes":
        (path.parent / "submission" / "scene.xml").write_bytes(b"different")
    elif change == "remove_submitted_directory":
        (path.parent / "submission").rename(path.parent / "other")
    else:
        key = {"report": "report_sha256", "source": "evaluator_source_sha256", "protocol": "protocol_sha256"}.get(change, change)
        receipt = jsonio.load(file)
        receipt[key] = "different"
        jsonio.dump(receipt, file)
    result = score(report, row, path)
    assert result["public_demo_evidence"]["status"] == reason
    assert all(x is None for x in result["public_demo_measures"].values())


def test_empty_region_zero_and_omitted_or_faulted_measurement_unknown(tmp_path):
    report, row, path = example(tmp_path)
    given = report["static"]["given_views"]
    empty = {"frames": 0, "ssim": None}
    for camera in given["views"]:
        given["by_view"][camera]["moved"] = empty.copy()
    given["object"]["moved"] = empty.copy()
    del given["scene"]["ssim"]
    report["static"]["held_out"]["ssim"] = -.15
    result = score(report, row, path, freeze=True)
    assert result["public_demo_evidence"]["zero_credit_missing_ssim"] == ["moved_region"]
    assert result["public_demo_measures"] == {"held_out_wrist": -.15, "moved_region": 0.,
           "given_scene": None, "target_region": .5, "interaction": 1.}
    fault = score(*example(tmp_path, status="evaluator_error", episode="fault"))
    assert all(x is None for x in fault["public_demo_measures"].values())


def test_explicit_null_and_native_view_weighting(tmp_path):
    report, row, path = example(tmp_path)
    report["static"]["held_out"]["ssim"] = None
    given = report["static"]["given_views"]
    given["by_view"]["ext1"]["scene"]["ssim"] = None
    given["scene"]["ssim"] = .6
    result = score(report, row, path, freeze=True)
    assert result["public_demo_evidence"]["zero_credit_missing_ssim"] == ["held_out_wrist"]
    assert result["public_demo_measures"]["held_out_wrist"] == 0.
    assert result["public_demo_measures"]["given_scene"] == .6


def test_contradictory_or_unbounded_ssim_rejected(tmp_path):
    report, row, path = example(tmp_path)
    report["static"]["given_views"]["by_view"]["ext1"]["scene"]["ssim"] = 1.5
    with pytest.raises(ValueError, match="frame-supported"):
        score(report, row, path, freeze=True)
    report["static"]["given_views"]["by_view"]["ext1"]["scene"]["ssim"] = .25
    with pytest.raises(ValueError, match="frame-weighted"):
        score(report, row, path, freeze=True)


def test_evidence_for_distinct_cohorts_and_contradictory_absence(tmp_path):
    first = score(*example(tmp_path, episode="one"))
    report,row,path = example(tmp_path, episode="two")
    receipt = jsonio.load(path.parent / "demo-evidence.json")
    receipt["cohort"] = "other"
    jsonio.dump(receipt, path.parent / "demo-evidence.json")
    second = score(report,row,path)
    with pytest.raises(ValueError, match="distinct"):
        public_demo_score({"one": first, "two": second}, ["one", "two"])
    report.update(status="no_scene", error="no scene.xml")
    invalid = score(report,row,path, freeze=True)
    assert invalid["public_demo_evidence"]["status"] == "unconfirmed_submission_outcome"
    assert all(x is None for x in invalid["public_demo_measures"].values())


def test_submission_symlink_is_never_traversed(tmp_path):
    report, row, path = example(tmp_path)
    try:
        (path.parent/"submission"/"leak").symlink_to(tmp_path/"elsewhere")
    except OSError:
        pytest.skip("host prohibits symlinks")
    with pytest.raises(ValueError, match="symbolic link"):
        score(report,row,path)


def replay_row(tmp_path, pattern, contact=None, limits=None, outcome=None):
    report, _, path = example(tmp_path, episode=pattern)
    checks = {k: bit == "1" for k, bit in zip(REPLAY, pattern)}
    replay = {key: {"pass": value} for key, value in checks.items()}
    if contact:
        replay["contact_points"].update(contact)
    if outcome:
        replay["replay_outcome"].update(outcome)
    report["passed"] = all(checks.values())
    report["dynamic"] = {"tasks": {"replay": replay, "verdict": checks, "passed": report["passed"]}}
    if limits is not None:
        report["protocol"] = {"limits": limits}
        report["protocol_sha256"] = jsonio.canonical_sha256(report["protocol"])
        receipt_path = path.parent / "demo-evidence.json"
        receipt = jsonio.load(receipt_path)
        receipt["protocol_sha256"] = report["protocol_sha256"]
        jsonio.dump(receipt, receipt_path)
    row = demo_outcome(report)
    row.update(score(report, row, path, freeze=True))
    return row


def test_recorded_task_outcomes_compare_lift_and_placement_on_the_same_episodes(tmp_path):
    components = {"000": (False, False), "010": (True, False), "100": (False, True),
                  "011": (True, True), "101": (None, True), "111": (False, True)}
    rows = {key: replay_row(tmp_path, key, outcome={"rose_with_gripper": lift, "relation_ok": placed})
            for key, (lift, placed) in components.items()}
    rows["001"] = replay_row(tmp_path, "001", outcome={"rose_with_gripper": True, "relation_ok": True})
    rows["001"]["public_demo_evidence"]["source_bound"] = False
    result = public_demo_score(rows, [*rows, "absent"])["replay_breakdown"]
    assert result["recorded_task_outcomes"] == {
        "measured_items": 4, "lift_passes": 2, "placement_passes": 2, "lift_and_placement_passes": 1,
        "missing_components": ["101"], "inconsistent_items": ["111"]}
    assert result["measured_items"] == 6


def test_breakdown_counts_only_verified_measured_replays(tmp_path):
    patterns = [f"{i:03b}" for i in range(8)]
    rows = {p: replay_row(tmp_path, p) for p in patterns}
    assert public_demo_score(rows, rows)["interaction_0_100"] == 12.5
    for status in ("evaluator_error", "no_scene", "scored"):
        report, row, path = example(tmp_path, status=status, episode=status)
        rows[status] = dict(row, **score(report, row, path))
    report, row, path = example(tmp_path, episode="unbound")
    (path.parent / "demo-evidence.json").unlink()
    rows["unbound"] = dict(replay_checks=dict.fromkeys(REPLAY, True), **score(report, row, path))
    result = public_demo_score(rows, [*rows, "absent"])
    assert result["interaction_0_100"] is None
    b = result["replay_breakdown"]
    assert b["check_order"] == list(REPLAY)
    assert (b["eligible_items"], b["measured_items"]) == (13, 8)
    assert b["excluded"] == dict(missing_report=1, unverified=1, evaluator_error=1,
                                 reconstruction_failure=1, unavailable_checks=1)
    assert b["pass_combinations"] == dict.fromkeys(patterns, 1)
    assert b["failed_checks"] == dict(exactly_one=3, two_or_more=4, all_three=1)
    assert b["release_height_only"]["unavailable"] == {"011": "unavailable_protocol"}


@pytest.mark.parametrize("changes,expected", [
    ({}, "confirmed"),
    ({"release_z_error_m": .02}, "inconsistent_measurements"),
    ({"release_xy_error_m": .0201}, "other_contact_failure"),
    ({"width_ok": False, "width_error_m": .0061}, "other_contact_failure"),
    ({"position_error_m": .0201}, "inconsistent_measurements"),
    ({"grasp_hit": False}, "inconsistent_measurements"),
    ({"release_z_error_m": None}, "unavailable_measurements"),
    ({"release_over_target": None}, "unavailable_measurements"),
    ({"release_over_target": False, "release_z_error_m": None}, "other_contact_failure"),
])
def test_release_height_only_uses_embedded_limits_and_measurements(tmp_path, changes, expected):
    contact = dict(grasp_hit=True, position_ok=True, width_ok=True, release_over_target=True, release_ok=False,
                   position_error_m=.02, width_error_m=.006, release_xy_error_m=.02, release_z_error_m=.021)
    contact.update(changes)
    row = replay_row(tmp_path, "011", contact, {"position_m": .02, "width_m": .006})
    result = public_demo_score({"011": row}, ["011"])
    assert result["demo_track_score_0_100"] == pytest.approx(28.75)
    assert row["release_height_diagnostic"]["status"] == expected
    height = result["replay_breakdown"]["release_height_only"]
    if expected == "confirmed":
        assert row["release_height_diagnostic"] == dict(status=expected, release_over_target=True,
                                                        position_limit_m=.02, width_limit_m=.006)
        assert height["confirmed_z_errors_m"] == {"011": .021}
    else:
        assert not height["confirmed_z_errors_m"]
        if expected == "other_contact_failure":
            assert height["other_contact_failures"] == 1
        else:
            assert height["unavailable"] == {"011": expected}


@pytest.mark.parametrize("limits", [{}, {"position_m": True, "width_m": .008},
                                    {"position_m": .03, "width_m": -1}])
def test_invalid_limits_never_default_to_paper_values(tmp_path, limits):
    row = replay_row(tmp_path, "011", limits=limits)
    assert row["release_height_diagnostic"] == {"status": "unavailable_limits"}


def test_unbound_contact_failure_has_no_release_attribution(tmp_path):
    replay_row(tmp_path, "011", limits={"position_m": .03, "width_m": .008})
    path = tmp_path / "011" / "report.json"
    (path.parent / "submission" / "objects.json").write_bytes(b"changed")
    report = jsonio.load(path)
    row = demo_outcome(report)
    row.update(score(report, row, path))
    assert "release_height_diagnostic" not in row
    b = public_demo_score({"011": row}, ["011"])["replay_breakdown"]
    assert b["excluded"]["unverified"] == 1 and b["measured_items"] == 0
    assert b["release_height_only"] == dict(confirmed_z_errors_m={}, other_contact_failures=0, unavailable={})
