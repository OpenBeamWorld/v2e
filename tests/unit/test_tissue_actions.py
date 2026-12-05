# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import copy
import itertools
import json
import math
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from openbeam_v2e.score import tissue_actions as suite


def sample(width, phase, loaded):
    return {"phase": phase, "body": {"nodes": {"a": (5, 6, 7), "b": (5, 6 + width, 7)}},
            "label": {"solver_two_pad": loaded, "solver_pad_force_n": {"fixed": float(loaded), "moving": 1.}}}


class TissueActions(unittest.TestCase):
    def test_each_jaw_clearance_stops_at_first_contact(self):
        initial = {"nodes": {"f000": [0, 0, 0], "f100": [0, .20, 0],
                             "f010": [-.06, 0, 0], "f001": [0, 0, .05]}}
        pads = [{"a"}, {"b"}]

        def observed(step, fixed, moving, height, phase="descend"):
            return {"phase": phase, "state": {"physics_step": step},
                    "body": {"pads": {"a": [fixed, 0, height], "b": [moving, 0, height]}}}

        frames = [observed(100, -.08, .03, .08),  # above the specimen
                  observed(200, -.061, .016, .04), observed(300, -.059, .014, .03),
                  observed(400, -.05, .01, .03),  # first observed contact
                  observed(500, -.03, .001, .03)]
        labels = [{"released": free} for free in (True, True, True, True, False, True)]
        # A tilted wrist can bring the fixed pad to specimen height while the other is above it.
        frames[2]["body"]["pads"]["b"][2] = .07
        measurement = suite.approach_clearance(initial, frames, labels, pads)
        self.assertEqual(measurement["free_descent_samples"], 3)
        self.assertEqual(measurement["height_overlap_samples_by_pad"], {"fixed": 2, "moving": 1})
        self.assertEqual(measurement["last_free_sample"]["height_overlap"], {"fixed": True, "moving": False})
        self.assertEqual(measurement["first_observed_contact"]["physics_step"], 400)
        self.assertAlmostEqual(measurement["minimum_at_specimen_height_by_pad"]["fixed"]["clearance_m"], -.001)
        self.assertAlmostEqual(measurement["minimum_at_specimen_height_by_pad"]["moving"]["clearance_m"], .016)
        self.assertAlmostEqual(measurement["last_free_sample"]["clearance_m"]["moving"], .014)
        # Pad names belong to the native triangles even when the moving jaw is on the other side.
        mirrored = suite.approach_clearance(initial, frames, labels, list(reversed(pads)))
        self.assertAlmostEqual(mirrored["minimum_at_specimen_height_by_pad"]["moving"]["clearance_m"], -.001)
        frames[3]["phase"] = "close"
        after_descent = suite.approach_clearance(initial, frames, labels, pads)
        self.assertEqual(after_descent["first_observed_contact"]["phase"], "close")
        self.assertEqual(after_descent["last_free_sample"], measurement["last_free_sample"])
        labels[1]["released"] = False
        unmeasured = suite.approach_clearance(initial, frames, labels, pads)
        self.assertEqual(unmeasured["free_descent_samples"], 0)
        self.assertIsNone(unmeasured["minimum_at_specimen_height_by_pad"]["fixed"])
        self.assertIsNone(unmeasured["last_free_sample"])

    def setUp(self):
        self.spec = {"schema": "openbeam.tissue-actions/1", "assets": {
            "layered": {"material": "tissue.json", "damping_ratio": .25},
            "coupled": {"assembly": "a.json"}, "fragile": {"material": "f.json", "failure_strain": .001}},
            "cases": [
                {"id": "layered-squeeze", "asset": "layered", "action": "squeeze", "markers": ["f000","f100"]},
                {"id": "layered-pickup", "asset": "layered", "action": "pickup"},
                {"id": "coupled-drop", "asset": "coupled", "action": "drop"},
                {"id": "fragile-drop", "asset": "fragile", "action": "drop", "control": "fracture"}]}
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_partial_and_unavailable_cases_stay_in_denominator(self):
        p = {"suite": self.spec, "selected": ["layered-squeeze", "layered-pickup", "fragile-drop"]}
        rows = {"layered-squeeze": {"status": "passed", "stable": "passed"},
                "layered-pickup": {"status": "unmeasured", "stable": "unmeasured"},
                "fragile-drop": {"status": "failed", "stable": "failed",
                                "native": {"gates": {"native_load": "passed"}, "contact_reasons": ["broken_beams"],
                                           "drop_measurements": {"final_broken_beams": 12}}}}
        r = suite.summarize(p, rows)
        self.assertEqual(r["scope"], "selected")
        self.assertEqual(r["action_runs"], dict(passed=1, failed=0, unmeasured=1, total=2, success_rate=.5))
        self.assertEqual(r["stable_assets"]["unmeasured"], 1)
        self.assertEqual(r["fracture_controls"], dict(confirmed=1, total=1))
        del rows["fragile-drop"]["native"]["gates"]["native_load"]
        self.assertEqual(suite.summarize(p, rows)["fracture_controls"]["confirmed"], 0)

    def test_configuration_refuses_duplicate_or_unexecutable_cases(self):
        suite.validate(self.spec)
        for case in (dict(id="layered-squeeze", asset="layered", action="drop"),
                     dict(id="../case", asset="layered", action="drop"),
                     dict(id="case", asset="coupled", action="pickup"),
                     dict(id="case", asset="layered", action="squeeze", markers=["x", "x"])):
            with self.subTest(case=case):
                spec = copy.deepcopy(self.spec)
                spec["cases"].append(case)
                with self.assertRaises(ValueError):
                    suite.validate(spec)

    def test_squeeze_is_material_relative_and_recovery_includes_overshoot(self):
        report = {"initial_object": {"nodes": {"a": [0, 0, 0], "b": [1, 0, 0]}},
                  "samples": [sample(.01, "close", False), sample(.75, "hold", True),
                              *[sample(1.025, "retreat", False) for _ in range(10)]]}
        r = suite.marker_response(report, ["a", "b"])
        self.assertEqual(r["loaded_samples"], 1)
        self.assertAlmostEqual(r["compression_fraction"], .25)
        self.assertAlmostEqual(r["recovery_fraction"], .9)
        report["samples"][1]["label"]["solver_pad_force_n"]["moving"] = 0
        r = suite.marker_response(report, ["a", "b"])
        self.assertIsNone(r["compression_fraction"])
        self.assertIsNone(r["recovery_fraction"])

    def test_pickup_requires_the_whole_terminal_hold(self):
        holds = [{"phase": "lift_hold", "label": {"object_rise_m": .049}} for _ in range(12)]
        holds[-7]["label"]["object_rise_m"] = .039
        holds[0]["label"]["object_rise_m"] = 0.
        r = suite.pickup_response({"samples": holds})
        self.assertEqual(r["hold_samples"], 10)
        self.assertAlmostEqual(r["min_travel_fraction"], .78)
        with self.assertRaises(ValueError):
            suite.pickup_response({"samples": holds[:8]})

    def test_signed_volume_under_rigid_motion_inversion_and_collapse(self):
        shape = [2, 1, 1]
        rest = {"f%d%d%d" % (i, j, k): (.2*i, .1*j, .1*k)
                for i, j, k in itertools.product(range(3), range(2), range(2))}
        orbit = {n: (-y - 7, x + 11, z + 10) for n, (x, y, z) in rest.items()}
        r = suite.volume_integrity(shape, rest, orbit)
        self.assertEqual(r["tetrahedra"], 12)
        self.assertAlmostEqual(r["rest_volume_m3"], .004)
        self.assertAlmostEqual(r["volume_change_fraction"], 0)
        self.assertEqual(r["inverted_fraction"], 0)
        mirror = {n: (-x, y, z) for n, (x, y, z) in rest.items()}
        self.assertEqual(suite.volume_integrity(shape, rest, mirror)["inverted_fraction"], 1)
        flat = {n: (x, y, 0) for n, (x, y, z) in rest.items()}
        self.assertEqual(suite.volume_integrity(shape, rest, flat)["collapsed_tetrahedra"], 12)
        for source, measured in ((flat, orbit), (rest, {}), (rest, dict(orbit, f000=(math.nan, 0, 0)))):
            with self.assertRaises(ValueError):
                suite.volume_integrity(shape, source, measured)

    def capture_grasp(self, *, signed_volume=False, declare_rest=False):
        """An analytic uniformly compressed cube assembled entirely inside the offline test."""
        asset = self.root / "assets/layered"
        case = self.root / "cases/layered-squeeze"
        asset.mkdir(parents=True)
        case.mkdir(parents=True)
        rest = {"f%d%d%d" % p: [v*.05 for v in p] for p in itertools.product(range(2), repeat=3)}
        beams = [(a,b) for a,b in itertools.combinations(rest, 2) if sum(x != y for x,y in zip(a,b)) == 1]
        part = {"slotType":"main", "nodes":[["id","posX","posY","posZ"], {"nodeWeight":.01},
                *[[n,*p] for n,p in rest.items()]], "beams":[["id1:","id2:"], *beams],
                "triangles":[["id1:","id2:","id3:"], ["f000","f100","f010"]]}
        sides = {"fixed":["gc00","gc01","gc10"], "moving":["mc00","mc01","mc10"]}
        manifest = {"objects":[{"id":"object","label":"cube","body_names":["so101_foam"]}]}
        (asset / "objects.json").write_text(json.dumps(manifest))
        with ZipFile(asset / "asset.zip","w") as z:
            z.writestr("vehicles/so101_foam/so101_foam.jbeam",json.dumps({"so101_foam":part}))
            z.writestr("vehicles/so101/so101.jbeam",json.dumps({"so101":{
                "triangles":[["id1:","id2:","id3:"], *sides.values()]}}))
            material = {"shape_xyz":[1,1,1]}
            if declare_rest:
                material["rest_nodes_m"] = [rest[f"f{x}{y}{z}"] for z, y, x in itertools.product(range(2), repeat=3)]
            if signed_volume:
                material["signed_volume_guard"] = True
                z.writestr("vehicles/so101_foam/lua/tissue_volume.lua", "return {}")
            z.writestr("vehicles/so101_foam/tissue_material.json",json.dumps(material))
            z.writestr("vehicles/so101_foam/tissue_parameters.json",json.dumps({"damping_ratio":.25,"failure_strain":None}))
        digest = suite.digest(asset / "asset.zip")
        hosts = {"executable_sha256":"a"*64,"terrain_sha256":"b"*64}
        plan = {"schema":"openbeam.tissue-action-run/1","suite":self.spec,"selected":["layered-squeeze"],
                "hosts":hosts,"assets":{"layered":{"package_sha256":digest}}}
        (self.root / "plan.json").write_text(json.dumps(plan))
        raw = dict(hosts, schema="openbeam.so101-native-grasp/1", physics_step_s=.0005, control_hz=20,
                   package_sha256=digest, grip_target_rad=.45, close_seconds=3., grip_lead_rad=.02,
                   tip_height_m=.009, probe_clearance_m=None, prompt_switches=False, robot=2,
                   tissue_action="supported_squeeze_release", object="so101_foam.jbeam", verdict={"passed":False},
                   samples=[])
        for i, phase in enumerate(["initial"] + ["hover"]*60 + ["descend"]*60 + ["close"]*60 + ["hold"]*20
                                  + ["release"]*40 + ["retreat"]*40):
            loaded = phase in ("close","hold")
            state = dict(sim_time=i*.05, physics_time=i*.05, physics_step=100*i, physics_steps=100*i,
                         sim_mode="stepped", robot={"instance_id":2}, broken_beams=0)
            p = {n:[x*(.8 if loaded else 1),y,z] for n,(x,y,z) in rest.items()}
            pads = {n:[0.,0.,.1] for part in sides.values() for n in part}
            contact = {"object_actor":1,"arm_actor":2,"nodes":{n:[0,0,0,0,0] for n in rest},
                       "pads":{n:[1,1,1.,0,0] if loaded else [0,0,0,0,0] for n in pads}}
            body = dict(nodes=p, node_count=8, beam_count=len(beams), pads=pads, broken_beams=0, arm_broken_beams=0,
                        contact=contact, beam_stress={"beams":[[a,b,.5,5.] for a,b in beams]}, sim_time=i*.05)
            if i:
                raw["samples"].append(dict(phase=phase, body=body, state=state, label={"solver_two_pad":False}))
            else:
                raw.update(initial_clock=state, initial_object=body)
        path = case / "grasp-report.json"
        if declare_rest:
            raw["source_nodes_m"] = rest
        path.write_text(json.dumps(raw))
        return raw, path

    def test_grasp_binds_declared_rest_geometry_to_the_recording(self):
        raw, path = self.capture_grasp(declare_rest=True)
        self.assertTrue(suite.score_tissue_actions(self.root)["passed"])
        raw["source_nodes_m"]["f100"] = [.049, 0., 0.]
        path.write_text(json.dumps(raw))
        item = suite.score_tissue_actions(self.root)["cases"]["layered-squeeze"]
        self.assertEqual(item["status"], "unmeasured")
        self.assertIn("recorded rest nodes", item["reason"])

    def test_signed_volume_crossing_between_recorded_poses_is_a_physical_rejection(self):
        _, path = self.capture_grasp(signed_volume=True)
        plan_file = self.root / "plan.json"
        plan = json.loads(plan_file.read_bytes())
        plan["schema"] = "openbeam.tissue-action-run/2"
        profile = path.parent / "home/My Games/Rigs of Rods/logs/RoR.log"
        profile.parent.mkdir(parents=True)
        prefix = "[RoR|BeamNG|VehicleLua] actor='so101_foam.jbeam' I openbeam_tissue_volume: tissueVolume "
        def event(reason,tick,minimum,refused=0):
            return (prefix + f"reason={reason} tets=6 nodes=8 steps={tick} loaded=0 brokenTets=0 "
                    f"minJ={minimum} maxCriterion=0 maxInternalN=0 refused={refused}\n")
        def measure(events, actor=1):
            start = f"[RoR|Diag] actor_created instance_id={actor} origin=UNKNOWN vehicle='so101_foam.jbeam' config='' physics_step=0\n"
            profile.write_text(start+events, encoding="utf8")
            plan["native_volume_logs"] = {"layered-squeeze":{"raw_sha256":suite.digest(path),"log_sha256":suite.digest(profile)}}
            plan_file.write_text(json.dumps(plan))
            return suite.score_tissue_actions(self.root)["cases"]["layered-squeeze"]
        initial = event("bound",0,1)
        positive = initial + "".join(event("native-ticks",i,.4) for i in range(2000,28001,2000))
        negative = initial+event("first-nonpositive-f000-f100-f110-f111",325,-.01)
        negative += "".join(event("native-ticks",i,-.01) for i in range(2000,28001,2000))
        self.assertEqual(measure(positive)["status"],"passed")
        case = measure(negative)
        self.assertEqual(case["status"],"failed")
        self.assertEqual(case["trajectory_orientation"]["nonpositive_observations"],0)
        self.assertEqual(case["native_volume"]["first_nonpositive"]["active_tick"],325)
        self.assertIn("native_volume_inversion",case["native"]["reasons"])
        refusal = measure(initial+event("supplemental-tangent-exceeds-budget",49,1,1))
        self.assertEqual(refusal["status"],"unmeasured")
        self.assertEqual(refusal["native_volume"]["refusal"]["active_tick"],49)
        incomplete = measure(initial+event("native-ticks",2000,.4))
        self.assertEqual(incomplete["status"],"unmeasured")
        self.assertTrue(incomplete["native_volume"]["unresolved_checkpoint_gap"])
        for events, actor in [(positive,3),(initial+event("native-ticks",4000,.4),1),
                              (initial+event("native-ticks",2000,-.4),1)]:
            with self.subTest(events=events[-80:],actor=actor):
                self.assertEqual(measure(events,actor)["status"],"unmeasured")
        measure(positive)
        profile.write_text(profile.read_text()+"altered")
        self.assertEqual(suite.score_tissue_actions(self.root)["cases"]["layered-squeeze"]["status"],"unmeasured")
        profile.unlink()
        self.assertEqual(suite.score_tissue_actions(self.root)["cases"]["layered-squeeze"]["status"],"unmeasured")

    def test_standalone_action_replay_ignores_fabricated_summaries_and_checks_telemetry(self):
        raw, path = self.capture_grasp()
        (self.root / "results.json").write_text('{"passed":false}')
        r = suite.score_tissue_actions(self.root)
        self.assertTrue(r["passed"], str(r))
        item = r["cases"]["layered-squeeze"]
        self.assertAlmostEqual(item["squeeze"]["compression_fraction"], .2)
        self.assertAlmostEqual(item["squeeze"]["recovery_fraction"], 1.)
        self.assertEqual(item["trajectory_orientation"]["nonpositive_observations"], 0)
        self.assertIsNone(item["trajectory_orientation"]["first_nonpositive"])
        for row in raw["samples"]:
            row["label"]["solver_two_pad"] = True
            for k in row["body"]["contact"]["pads"]:
                row["body"]["contact"]["pads"][k] = [0,0,0,0,0]
        raw["verdict"]["passed"] = True
        path.write_text(json.dumps(raw))
        item = suite.score_tissue_actions(self.root)["cases"]["layered-squeeze"]
        self.assertEqual(item["status"], "failed")
        self.assertEqual(item["squeeze"]["loaded_samples"], 0)
        raw["samples"][1]["state"]["physics_steps"] += 1
        path.write_text(json.dumps(raw))
        self.assertEqual(suite.score_tissue_actions(self.root)["action_runs"]["unmeasured"], 1)

    def test_transient_fold_records_its_phase_even_when_the_endpoints_recover(self):
        raw, path = self.capture_grasp()
        sample = next(s for s in raw["samples"] if s["phase"] == "hold")
        index = raw["samples"].index(sample)
        for node in sample["body"]["nodes"].values():
            node[0] *= -1
        path.write_text(json.dumps(raw))
        item = suite.score_tissue_actions(self.root)["cases"]["layered-squeeze"]
        trajectory = item["trajectory_orientation"]
        self.assertEqual(trajectory["observations"], len(raw["samples"]) + 1)
        self.assertEqual(trajectory["nonpositive_observations"], 1)
        self.assertEqual(trajectory["minimum"], trajectory["first_nonpositive"])
        self.assertEqual(trajectory["minimum"]["sample_index"], index)
        self.assertEqual(trajectory["minimum"]["phase"], "hold")
        self.assertEqual(len(trajectory["minimum"]["nodes"]), 4)
        self.assertLess(trajectory["minimum"]["signed_volume_ratio"], 0.)
        self.assertEqual(item["volumes"]["settled"]["inverted_fraction"], 0.)
        self.assertEqual(item["volumes"]["end"]["inverted_fraction"], 0.)

    def test_missing_assets_or_escape_cannot_become_a_pass(self):
        self.capture_grasp()
        case = self.root / "assets/layered/asset.zip"
        case.write_bytes(b"changed")
        self.assertEqual(suite.score_tissue_actions(self.root)["action_runs"]["unmeasured"], 1)
        with self.assertRaisesRegex(ValueError, "escapes run"):
            suite.bounded(self.root, "..", "outside.json")

    def test_named_fractures_bind_to_archive_and_survive_replay(self):
        raw, path = self.capture_grasp()
        edges = [r[:2] for r in raw["initial_object"]["beam_stress"]["beams"]]
        raw["initial_object"]["tissue_beam_state"] = [[j, a, b, False] for j, (a, b) in enumerate(edges)]
        for i, row in enumerate(raw["samples"]):
            body = row["body"]
            body["tissue_beam_state"] = [[2, *reversed(edges[2]), True]] if i >= 80 else []
            body["broken_beams"] = int(i >= 80)
        path.write_text(json.dumps(raw))
        r = suite.score_tissue_actions(self.root)["cases"]["layered-squeeze"]
        self.assertEqual(r["status"], "failed")
        metrics = r["native"]["metrics"]
        first = {"phase": "descend", "physics_step": 8100, "object_total": 1, "arm_total": 0,
                 "new_tissue_beams": [{"native_index": 2, "nodes": sorted(edges[2])}]}
        self.assertTrue(metrics["named_tissue_breaks_available"])
        self.assertEqual(metrics["breakage_events"], [first])
        self.assertEqual(metrics["first_observed_break"], first)
        # Old receipts can identify a count transition without naming its beam.
        del raw["initial_object"]["tissue_beam_state"]
        for row in raw["samples"]:
            del row["body"]["tissue_beam_state"]
        path.write_text(json.dumps(raw))
        old = suite.score_tissue_actions(self.root)["cases"]["layered-squeeze"]["native"]["metrics"]
        self.assertFalse(old["named_tissue_breaks_available"])
        self.assertEqual(old["first_observed_break"], dict(first, new_tissue_beams=None))

    def test_legacy_readiness_uses_native_attempts_without_inventing_markers(self):
        raw, _ = self.capture_grasp()
        (self.root / "plan.json").unlink()
        material = {"shape_xyz":[1,1,1]}
        material_file = self.root / "material-map.json"
        material_file.write_text(json.dumps(material))
        receipt = {"schema":"openbeam.tissue-readiness/1", "action":"supported_squeeze_release", "require_lift":False,
                   "authored_damping_ratio":0., "map_sha256":suite.digest(material_file), "grip_target_rad":.32,
                   "tail_samples":10, "maximum_tail_beam_strain_span":.02, "failure_strain":None,
                   "attempts":[], "passed":False}
        with ZipFile(self.root / "assets/layered/asset.zip") as z:
            source = {n:z.read(n) for n in z.namelist()}
        for i, damping in enumerate([0.,.25],1):
            folder = self.root / f"attempt-{i:02}"
            native = folder / "native"
            native.mkdir(parents=True)
            archive = folder / "trial.zip"
            parameters = {"failure_strain":None, "damping_ratio":damping,
                          "material_map_sha256":suite.hashlib.sha256(suite.canonical(material)).hexdigest()}
            with ZipFile(archive,"w") as z:
                for name, data in source.items():
                    if name.endswith("/tissue_parameters.json"):
                        data = json.dumps(parameters)
                    elif name.endswith("/so101_foam.jbeam"):
                        part = json.loads(data)
                        part["so101_foam"]["beams"].insert(1, {"beamDamp":damping})
                        data = json.dumps(part)
                    z.writestr(name,data)
            trial = dict(copy.deepcopy(raw), tissue=parameters, grip_target_rad=.32, package_sha256=suite.digest(archive))
            if i == 1:
                trial["samples"][-4]["body"]["nodes"]["f100"][0] *= .92
            report = native / "grasp-report.json"
            report.write_text(json.dumps(trial))
            receipt["attempts"].append({"package":archive.relative_to(self.root).as_posix(),
                "report":report.relative_to(self.root).as_posix(), "damping_ratio":damping,
                "package_sha256":suite.digest(archive), "passed": i == 1})
        path = self.root / "readiness.json"
        path.write_text(json.dumps(receipt))
        result = suite.score_tissue_actions(self.root)
        self.assertEqual(result["schema"], "v2e.tissue-readiness-score/1")
        self.assertEqual([r["status"] for r in result["attempts"]], ["failed","passed"])
        self.assertTrue(result["repair"]["verified"])
        self.assertEqual(result["marker_response"], "unmeasured")
        self.assertNotIn("squeeze", result["attempts"][1])
        self.assertGreater(result["attempts"][1]["native"]["metrics"]["squeeze_incremental_strain"],.1)
        trial["terrain_sha256"] = "c"*64
        report.write_text(json.dumps(trial))
        different_scene = suite.score_tissue_actions(self.root)
        self.assertFalse(different_scene["repair"]["verified"])
        receipt["attempts"][1]["report"] = receipt["attempts"][0]["report"]
        path.write_text(json.dumps(receipt))
        corrupted = suite.score_tissue_actions(self.root)
        self.assertEqual(corrupted["attempts"][1]["status"], "unmeasured")
        self.assertIsNone(corrupted["repair"]["verified"])

    def test_rejects_changed_indices_missing_flags_and_invalid_break_increments(self):
        asset = {"beams": [["a","b"],["b","c"]], "counts": {"authored_nodes":3,"beams":2}}
        settled = {"broken_beams":0, "arm_broken_beams":0, "tissue_beam_state": [[0,"a","b",False],[1,"b","c",False]]}
        def event(step, flags, n):
            return {"state":{"physics_steps":step}, "phase":"hold",
                    "body":{"broken_beams":n,"arm_broken_beams":0,"tissue_beam_state":flags}}
        first = event(100, [[0,"a","b",True]], 1)
        for bad in (event(200, [[0,"b","c",True]], 1), event(200, [], 1),
                    event(200, [[0,"a","b",True],[1,"b","c",True]], 1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                suite.fracture_history({"initial_clock":{"physics_steps":0},"initial_object":settled,
                                       "samples":[first,bad]}, asset)
        broken_topology = dict(settled, tissue_beam_state=[[0,"a","b",False],[1,"a","c",False]])
        with self.assertRaisesRegex(ValueError,"submitted topology"):
            suite.fracture_history({"initial_clock":{"physics_steps":0},"initial_object":broken_topology,
                                   "samples":[]}, asset)

    def test_drop_requires_actual_breaks_and_valid_clock_before_control_gets_credit(self):
        asset = {"nodes":{"n":(0.,0.,0.)}, "counts":{"authored_nodes":8, "beams":12},"body":"fixture"}
        raw = dict(schema="openbeam.object-contact/1", step_s=.0005, sample_interval_steps=100,
                   body="fixture", expected_nodes=8, expected_beams=12, free_nodes=1, drop_m=.15, actor_id=1)
        raw["samples"] = [dict(valid=True, actor_id=1, nodes=8, beams=12, physics_steps=i*100,
                           ground_contact_nodes=int(i>0), ground_contact_force_n=.5 if i else 0., reset_count=0,
                           broken_beams=int(i>=5), max_speed_mps=0., max_abs_beam_stress_n=0.,
                           bottom_clearance_m=0. if i else .15) for i in range(61)]
        item = suite.drop_result(raw,asset)
        self.assertEqual(item["status"],"failed")
        self.assertEqual(item["native"]["drop_measurements"]["first_observed_break_step"],500)
        raw["samples"][-1]["max_speed_mps"] = float("nan")
        with self.assertRaises(ValueError):
            suite.drop_result(raw,asset)
