# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Replay contacts attributed to links, geoms and phases under the released free-space rule."""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from openbeam_v2e.schema import jsonio
from openbeam_v2e.score import robosimready_contacts
from openbeam_v2e.score.robosimready_contacts import (
    SCHEMA,
    ContactRow,
    attribute_contacts,
    instrumented_replay,
    phase_of,
)

EVENTS = {"closing": 10, "settled": 14, "opening": 30, "reopened": 34}
STEPS = 40
LISTED = ["moved", "target", "table"]
PAD, FOLLOWER, ARM = "robot/gripper/right_pad", "robot/gripper/left_follower", "robot/link6"
EPISODE = "GuptaLab+553d1bd5+2023-05-19-10h-43m-27s"


def row(step, robot=ARM, other="table", force=1., *, physics=None, point=(0., 0., 0.), penetration=0.):
    """One contact; each log step holds ten physics steps unless ``physics`` names one."""
    return ContactRow(physics_step=step * 10 if physics is None else physics, log_step=step, time_s=step / 15,
                      robot_body=robot, other_body=other, other_geom=other + "_collider", other_geom_type="box",
                      force_n=force, point=point, penetration_m=penetration)


def attribute(rows, *, steps=STEPS):
    return attribute_contacts(rows, EVENTS, steps=steps, listed=LISTED)


def counted(report):
    return {(g["robot_body"], g["other_body"], g["phase"]): g["counted_by_stock"] for g in report["attribution"]}


def test_holding_links_may_nudge_the_moved_object_before_closing_and_an_arm_link_may_not():
    report = attribute([row(5, PAD, "moved", 8.), row(5, FOLLOWER, "moved", 6.), row(5, ARM, "moved", 2.),
                        row(5, PAD, "table", 3.)])
    assert counted(report) == {(PAD, "moved", "approach"): False, (FOLLOWER, "moved", "approach"): False,
                               (ARM, "moved", "approach"): True, (PAD, "table", "approach"): True}
    assert report["stock_forbidden_peak_by_body"] == {"table": {"force_n": 3., "step": 5, "time_s": 5 / 15},
                                                      "moved": {"force_n": 2., "step": 5, "time_s": 5 / 15}}
    assert report["stock_forbidden_peak"] == {"body": "table", "force_n": 3., "step": 5, "time_s": 5 / 15}


def test_moved_object_is_exempt_while_held_and_counted_again_after_the_release_window():
    held = [row(step, link, "moved", 20.) for step in (10, 20, 36) for link in (PAD, ARM)]
    report = attribute([*held, row(20, PAD, "target", 4.), row(37, PAD, "moved", 7.)])
    assert counted(report) == {
        (PAD, "moved", "closing"): False, (ARM, "moved", "closing"): False, (PAD, "moved", "holding"): False,
        (ARM, "moved", "holding"): False, (PAD, "moved", "releasing"): False, (ARM, "moved", "releasing"): False,
        (PAD, "target", "holding"): True, (PAD, "moved", "retreat"): True}
    assert report["stock_forbidden_peak_by_body"]["moved"] == {"force_n": 7., "step": 37, "time_s": 37 / 15}
    # A log that ends inside the release window never counts the moved object again.
    assert attribute([row(35, PAD, "moved", 7.)], steps=36)["stock_forbidden_peak"]["force_n"] is None


def test_unlisted_body_is_reported_and_never_counted():
    report = attribute([row(5, ARM, "shelf", 50.), row(20, PAD, "shelf", 60.)])
    assert report["unlisted_bodies_touched"] == ["shelf"]
    assert counted(report) == {(ARM, "shelf", "approach"): False, (PAD, "shelf", "holding"): False}
    assert report["stock_forbidden_peak_by_body"] == {}
    assert report["stock_forbidden_peak"] == dict.fromkeys(("body", "force_n", "step", "time_s"))
    assert [g["peak_n"] for g in report["attribution"]] == [60., 50.]


def test_stock_peak_sums_one_physics_step_and_group_peak_is_one_contact():
    report = attribute([row(5, ARM, "table", 3., physics=50), row(5, PAD, "table", 4., physics=50),
                        row(5, PAD, "table", 2.5, physics=50), row(5, ARM, "table", 6., physics=51)])
    assert report["stock_forbidden_peak_by_body"]["table"]["force_n"] == 9.5
    assert [g["robot_body"] for g in report["attribution"]] == [PAD, ARM]  # by step sum, not by single contact
    groups = {g["robot_body"]: g for g in report["attribution"]}
    assert (groups[ARM]["peak_n"], groups[ARM]["peak_step_sum_n"]) == (6., 6.)
    assert (groups[PAD]["peak_n"], groups[PAD]["peak_step_sum_n"]) == (4., 6.5)
    assert (groups[ARM]["contacts"], groups[ARM]["physics_steps"]) == (2, 2)
    assert (groups[PAD]["contacts"], groups[PAD]["physics_steps"]) == (2, 1)
    assert report["contacts"] == 4


@pytest.mark.parametrize("step, phase", [(0, "approach"), (9, "approach"), (10, "closing"), (13, "closing"),
                                         (14, "holding"), (29, "holding"), (30, "releasing"), (36, "releasing"),
                                         (37, "retreat"), (39, "retreat")])
def test_phase_boundaries(step, phase):
    assert phase_of(step, EVENTS) == phase
    assert attribute([row(step)])["attribution"][0]["phase"] == phase


def test_group_keeps_peak_contact_location_and_log_step_range():
    report = attribute([row(3, ARM, "table", 2., point=(.1, .2, .3), penetration=.001),
                        row(7, ARM, "table", 9., point=(.4, .5, .6), penetration=.002),
                        row(8, ARM, "table", 1.), row(20, ARM, "table", 30.), row(8, ARM, "shelf", 99.)])
    assert [(g["other_body"], g["phase"]) for g in report["attribution"]] == [
        ("table", "holding"), ("table", "approach"), ("shelf", "approach")]
    approach = report["attribution"][1]
    assert approach == {
        "robot_body": ARM, "other_body": "table", "other_geom": "table_collider", "other_geom_type": "box",
        "phase": "approach", "counted_by_stock": True, "contacts": 3, "physics_steps": 3, "first_step": 3,
        "last_step": 8, "peak_n": 9., "peak_step": 7, "peak_time_s": 7 / 15, "peak_point": [.4, .5, .6],
        "peak_penetration_m": .002, "peak_step_sum_n": 9.}


def test_empty_log_leaves_peaks_unavailable():
    assert attribute([]) == {
        "contacts": 0, "unmeasured_contacts": 0, "attribution": [], "unlisted_bodies_touched": [],
        "stock_forbidden_peak": {"body": None, "force_n": None, "step": None, "time_s": None},
        "stock_forbidden_peak_by_body": {}}


def test_contact_without_a_finite_force_supplies_no_zero():
    report = attribute([row(5, ARM, "table", math.nan), row(6, ARM, "table", math.inf)])
    group, = report["attribution"]
    assert (report["contacts"], report["unmeasured_contacts"], group["contacts"], group["physics_steps"]) == (2, 2, 2, 2)
    assert group["counted_by_stock"] and (group["first_step"], group["last_step"]) == (5, 6)
    assert all(group[key] is None for key in ("peak_n", "peak_step", "peak_time_s", "peak_point",
                                              "peak_penetration_m", "peak_step_sum_n"))
    assert report["stock_forbidden_peak"]["force_n"] is None and report["stock_forbidden_peak_by_body"] == {}


def test_incomplete_events_and_rows_outside_the_log_rejected():
    with pytest.raises(ValueError, match="closing, settled, opening and reopened"):
        attribute_contacts([], {"closing": 1, "settled": 2, "opening": 3}, steps=STEPS, listed=LISTED)
    with pytest.raises(ValueError, match="event steps"):
        attribute_contacts([], {**EVENTS, "settled": 14.}, steps=STEPS, listed=LISTED)
    with pytest.raises(ValueError, match="outside the log"):
        attribute([row(STEPS)])


def test_report_values_are_plain_json_and_non_finite_numbers_become_null():
    plain = robosimready_contacts._plain({"axis": np.array([1., math.nan]), "rise": np.float64(math.inf), 3: (np.int64(2),),
                                          "ok": np.bool_(True), "measured_zero": 0.})
    assert plain == {"axis": [1., None], "rise": None, "3": [2], "ok": True, "measured_zero": 0.}
    assert jsonio.loads(jsonio.dumps(plain)) == plain


def test_command_writes_the_returned_report_and_refuses_unusable_inputs(tmp_path, monkeypatch, capsys):
    report = {"schema": SCHEMA, "status": "rejected", "episode": "sample", "passed": False, "rejected": ["no objects.json"]}

    def replay(episode, submission, *, stock_src, data_root):
        assert (episode, submission, stock_src, data_root) == ("sample", "submission", "stock", "data")
        return report

    monkeypatch.setattr(robosimready_contacts, "instrumented_replay", replay)
    out = tmp_path / "reports" / "sample.json"
    arguments = ["sample", "submission", str(out), "--stock", "stock", "--data", "data"]
    assert robosimready_contacts.main(arguments) == 0
    assert jsonio.load(out) == report
    assert jsonio.loads(capsys.readouterr().out)["status"] == "rejected"

    def refuse(*args, **kwargs):
        raise ValueError("stock_src holds no robosimready package")

    monkeypatch.setattr(robosimready_contacts, "instrumented_replay", refuse)
    out.unlink()
    assert robosimready_contacts.main(arguments) == 2
    assert not out.exists() and "no robosimready package" in capsys.readouterr().err


def directory(variable):
    value = os.environ.get(variable)
    return Path(value).resolve() if value and Path(value).is_dir() else None


@pytest.fixture
def released(tmp_path, monkeypatch):
    """The released evaluator checkout and its data, named by ROBOSIMREADY_STOCK and ROBOSIMREADY_DATA."""
    pytest.importorskip("mujoco")
    stock, data = directory("ROBOSIMREADY_STOCK"), directory("ROBOSIMREADY_DATA")
    if stock is None or data is None:
        pytest.skip("needs ROBOSIMREADY_STOCK and ROBOSIMREADY_DATA directories")
    monkeypatch.chdir(tmp_path)  # MuJoCo writes MUJOCO_LOG.TXT beside a compile warning
    return {"stock_src": stock, "data_root": data}


def test_released_admission_refuses_a_scene_without_a_verdict(released, tmp_path):
    path, data = list(sys.path), os.environ["ROBOSIMREADY_DATA"]
    empty = instrumented_replay(EPISODE, tmp_path, **released)
    assert (empty["status"], empty["error"], empty["passed"]) == ("no_scene", "no scene.xml", False)
    assert (sys.path, os.environ["ROBOSIMREADY_DATA"]) == (path, data)  # importing the evaluator leaves both as they were
    (tmp_path / "scene.xml").write_text(
        '<mujoco><worldbody><body name="moved"><freejoint/><geom size=".02"/></body>'
        '<body name="target"><joint name="hinge"/><geom size=".02"/></body></worldbody>'
        '<actuator><motor joint="hinge"/></actuator></mujoco>', encoding="utf-8")
    unlisted = instrumented_replay(EPISODE, tmp_path, **released)
    assert (unlisted["status"], unlisted["rejected"]) == ("rejected", ["no objects.json"])
    jsonio.dump({"objects": [{"id": "moved"}, {"id": "target"}]}, tmp_path / "objects.json")
    driven = instrumented_replay(EPISODE, tmp_path, **released)
    assert (driven["status"], driven["rejected"], driven["passed"]) == ("rejected", ["actuators or drives: motor"], False)
    assert not {"verdict", "attribution", "geometry"} & set(driven)
    with pytest.raises(ValueError, match="not an episode"):
        instrumented_replay("absent", tmp_path, **released)


def test_released_replay_attributes_forbidden_force_to_the_right_pad(released):
    submission = directory("ROBOSIMREADY_DEMO_SUBMISSION")
    if submission is None:
        pytest.skip(f"needs ROBOSIMREADY_DEMO_SUBMISSION, a submission directory for {EPISODE}")
    report = instrumented_replay(EPISODE, submission, **released)
    assert (report["schema"], report["status"], report["passed"]) == (SCHEMA, "scored", False)
    assert report["verdict"] == {"contact_points": True, "free_space": False, "replay_outcome": True}
    assert set(report["stock_forbidden_peak_by_body"]) == {"table", "target"}
    assert {g["robot_body"] for g in report["attribution"] if g["counted_by_stock"]} == {"robot/gripper/right_pad"}
    assert report["unlisted_bodies_touched"] == [] and report["unmeasured_contacts"] == 0
    # Newtons differ between platforms. Within one run the attributed peak is the evaluator's own number.
    assert report["stock_peak_difference_n"] == 0
    assert report["stock_forbidden_peak"]["force_n"] == report["free_space"]["max_contact_force_n"] > 5
    geometry = report["geometry"]
    closing, settled, opening, reopened = (geometry["events"][name] for name in ("closing", "settled", "opening", "reopened"))
    assert 0 < closing < settled < opening <= reopened < geometry["steps"]
    assert set(geometry["bodies"]) == set(report["object_ids"]) and geometry["release_z_signed_error_m"] is not None
    assert jsonio.loads(jsonio.dumps(report)) == report
