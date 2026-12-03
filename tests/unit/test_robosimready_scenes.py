# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import pytest

from openbeam_v2e.score.robosimready_scenes import public_scene_measures, public_scene_score
from openbeam_v2e.score.robosimready_suite import public_composites


@pytest.fixture
def room():
    protocol = {"standalone_approach_selection": {"budget_per_scene": 1, "source_objects": [{"id": "a"}]},
                "tasks": [{"id": "open:a", "kind": "open", "robot_profiles": ["arm"]},
                          {"id": "approach:a", "kind": "approach", "target_id": "a"}],
                "track_definition": {"profiles": ["arm", "humanoid"]},
                "metrics": {"pointcloud": {"fscore_thresholds_m": [.05, .1]}}}
    selection = {"selected": [{"gt_id": "a"}], "excluded_unmatched": [], "excluded_budget": [],
                 "excluded_no_collision": [], "gt_count": 1, "matched_count": 1, "eligible_count": 1,
                 "budget": 1, "selected_count": 1}
    results = [{"task_id": "open:a", "profile": "arm", "kind": "open", "status": "task_failure"},
               {"task_id": "approach:a", "profile": "arm", "kind": "approach", "status": "pass"},
               {"task_id": "approach:a", "profile": "humanoid", "kind": "approach", "status": "pass"}]
    types = {"status": "computed", "groundtruth_sha256": "truth", "objects": [{"correct": True}],
             "deformables": [{"correct": 1, "count": 2}],
             "rigid_correct": 1, "rigid_total": 1, "deformable_correct": 1, "deformable_total": 2}
    geo = {"objects": [{"id": "a", "matched": True}], "matched_objects": 1, "reference_objects": 1,
           "annotated_object_recall": 1., "object_dynamics": types}
    visual = {"status": "computed_provisional", "frames": [{"ssim": .1}, {"ssim": .5}], "mean_ssim": .3,
              "pointcloud": {"status": "computed_reported_only", "fscore_5cm": .2, "fscore_10cm": .7,
                             "cloud_fit": {"fscore_5cm": .95, "fscore_10cm": 1.}}}
    report = {"static": {"geometry": geo, "visual": visual},
              "dynamic": {"tasks": {"approach_selection": selection, "results": results}}}
    row = {"evaluator_error": False, "measurements": {"loadable": True, "physics_valid": True, "sim_ready": True},
           "public_scene_evidence": {"evaluator_matches_release": True, "submission_status": "reported"}}
    return report, row, protocol


def test_source_frame_geometry_and_per_room_interaction(room):
    report, row, protocol = room
    values = public_scene_measures(report, row, protocol, "truth")
    assert values == pytest.approx({"recall": 1., "correct_type": 2 / 3, "fscore_5cm": .2, "fscore_10cm": .7,
                                    "ssim": .3, "dynamic": 1., "interaction": 2 / 3})
    row["measurements"]["sim_ready"] = False
    failed = public_scene_measures(report, row, protocol, "truth")
    assert failed["interaction"] == 0 and failed["dynamic"] == 1
    cohort = {"a": {"public_scene_measures": values}, "b": {"public_scene_measures": failed}}
    whole = public_scene_score(cohort, ["a", "b"])
    expected = .5 / 3 + ((1 + 2 / 3) / 2 + .3 + (.2 + .7) / 2 + 1) / 8
    assert whole["scene_track_score_0_100"] == pytest.approx(100 * expected)
    partial = public_scene_score(cohort, ["a", "b", "c"])
    assert partial["scene_track_score_0_100"] is None
    assert partial["components"]["recall"]["unverified_ids"] == ["c"]


def test_incomplete_task_catalog_and_contradictory_measurements(room):
    report, row, protocol = room
    report["dynamic"]["tasks"]["results"].pop()
    assert public_scene_measures(report, row, protocol, "truth")["interaction"] is None
    report["static"]["visual"]["mean_ssim"] = .9
    with pytest.raises(ValueError, match="SSIM"):
        public_scene_measures(report, row, protocol, "truth")
    with pytest.raises(ValueError, match="different reference"):
        public_scene_measures(report, row, protocol, "other-truth")
    report["dynamic"]["tasks"]["approach_selection"]["eligible_count"] = 8
    with pytest.raises(ValueError, match="selection"):
        public_scene_measures(report, row, protocol, "truth")


def test_room_rejection_and_fault_have_distinct_credit(room):
    report, row, protocol = room
    report["dynamic"]["tasks"] = {}
    row["measurements"].update(loadable=False, sim_ready=False, physics_valid=None)
    assert all(v is None for v in public_scene_measures(report, row, protocol, "truth").values())
    report["error"] = "Missing scene.xml"
    assert set(public_scene_measures(report, row, protocol, "truth").values()) == {0.}
    row["public_scene_evidence"]["evaluator_matches_release"] = False
    assert all(v is None for v in public_scene_measures(report, row, protocol, "truth").values())


def test_public_composite_keeps_engines_and_rank_independent():
    scores = []
    for engine in ("mujoco", "isaac"):
        scores.extend([{"engine": engine, "track": "scenes", "public_scene_track": {"scene_track_score_0_100": 25}},
                       {"engine": engine, "track": "objects", "public_object_track": {"object_track_score_0_100": 70}},
                       {"engine": engine, "track": "demos", "public_demo_track": {
                           "demo_track_score_0_100": 10 if engine == "mujoco" else None}}])
    results = public_composites(scores)
    assert results["mujoco"]["overall_score_0_100"] == 35
    assert not results["mujoco"]["rank_verified"]
    assert results["isaac"]["overall_score_0_100"] is None
    assert public_composites(scores[:2]) == {}
