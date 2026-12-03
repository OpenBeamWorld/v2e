# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0

import hashlib

import pytest

from openbeam_v2e.schema import jsonio
from openbeam_v2e.score.robosimready_demos import PUBLIC_DEMO_SOURCE_SHA256, public_demo_item, public_demo_score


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
