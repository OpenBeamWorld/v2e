# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from openbeam_v2e.score.native_material import read_material
from openbeam_v2e.score.robosimready import _motion, _reference_points, _sample, _shape_score, score_robosimready


def package(path, *, triangles=None):
    manifest = {"objects": [{"id": "object", "body_names": ["sheet"], "label": "cloth"}]}
    part = {"slotType": "main", "nodes": [["id", "posX", "posY", "posZ"], {"nodeWeight": .01},
            ["a", 0, 0, 0], ["b", 2, 0, 0], ["c", 2, 1, 0], ["d", 0, 1, 0],
            {"fixed": True, "nodeWeight": 400}, ["camera", 99, 99, 99]],
            "beams": [["id1:", "id2:"], ["a", "b"], ["b", "c"], ["c", "d"], ["d", "a"]],
            "triangles": [["id1:", "id2:", "id3:"], ["a", "b", "c"], ["a", "c", "d"]]}
    if triangles is not None:
        part["nodes"] = [*part["nodes"][:2], ["o", 0, 0, 0], *[[str(i), i, 1, 0] for i in range(triangles + 1)]]
        part["beams"] = [part["beams"][0], *[["o", str(i)] for i in range(triangles + 1)]]
        part["triangles"] = [part["triangles"][0], {"optional": True},
                             *[["o", str(i), str(i + 1)] for i in range(triangles)]]
    with ZipFile(path, "w") as archive:
        archive.writestr("objects.json", json.dumps(manifest))
        archive.writestr("vehicles/sheet/sheet.jbeam", json.dumps({"sheet": part}))
    return path


def test_native_capacity_preserves_geometry_only_comparisons(tmp_path):
    limit = package(tmp_path / "limit.zip", triangles=3000)
    assert read_material(limit, for_native_run=True)["counts"]["collision_faces"] == 3000
    over = package(tmp_path / "over.zip", triangles=3001)
    assert read_material(over)["counts"]["collision_faces"] == 3001
    from openbeam_v2e.score import score_run
    capture = tmp_path / "contact.json"
    capture.write_text(json.dumps({"schema": "openbeam.object-contact/1", "loaded": False,
                                  "package_sha256": hashlib.sha256(over.read_bytes()).hexdigest(), "samples": []}))
    with pytest.raises(ValueError, match="3001 enabled triangles"):
        score_run(over, profile="native-drop", contact_report=capture)


def test_native_drop_scores_raw_motion_and_binds_package(tmp_path):
    from openbeam_v2e.score import score_run

    archive = package(tmp_path / "sheet.zip")
    rows = [{"valid": True, "actor_id": 1, "physics_steps": 800 + i * 100, "nodes": 5, "beams": 4,
             "ground_contact_nodes": 4 if i else 0, "ground_contact_force_n": .4 if i else 0.,
             "broken_beams": 0, "reset_count": 0, "bottom_clearance_m": 0. if i else .15,
             "max_speed_mps": 0., "max_abs_beam_stress_n": .01} for i in range(61)]
    raw = {"schema": "openbeam.object-contact/1", "loaded": True, "package_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
           "body": "sheet", "free_nodes": 4, "expected_nodes": 5, "expected_beams": 4,
           "step_s": .0005, "sample_interval_steps": 100, "drop_m": .15, "actor_id": 1,
           "samples": rows, "status": "failed"}
    evidence = tmp_path / "contact.json"

    def score():
        evidence.write_text(json.dumps(raw))
        return score_run(archive, profile="native-drop", contact_report=evidence)

    result = score()
    assert result["status"] == "passed"
    assert result["contact_report_sha256"] == hashlib.sha256(evidence.read_bytes()).hexdigest()
    rows[-4]["max_speed_mps"] = .051
    assert score()["native"]["contact_reasons"] == ["unsettled"]
    rows[30]["physics_steps"] += 1
    with pytest.raises(ValueError, match="discontinuous drop clock"):
        score()
    rows[30]["physics_steps"] -= 1
    rows[12]["broken_beams"] = 1
    with pytest.raises(ValueError, match="invalid cumulative break count"):
        score()
    rows[13]["reset_count"] = 1
    assert score()["native"]["contact_reasons"] == ["native_actor_reset"]
    rows[-1]["valid"] = False
    with pytest.raises(ValueError, match="drop actor changed"):
        score()
    raw["package_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="package digest mismatch"):
        score()


def frozen(tmp, reference):
    case_id = reference["case_id"]
    base = tmp / "data/benchmark"
    path = base / "objects" / case_id / "groundtruth/reference.json"
    path.parent.mkdir(parents=True)
    data = json.dumps(reference).encode()
    path.write_bytes(data)
    (base / "CHECKSUMS.json").write_text(json.dumps({path.relative_to(base).as_posix(): hashlib.sha256(data).hexdigest()}))
    return path


def test_fidelity_reads_the_frozen_size_and_free_nodes_only(tmp_path):
    z = package(tmp_path / "sheet.zip")
    case = "input_2d_001"
    reference = {"case_id": case, "size": {"size_m": [0, 1, 1.6], "kind": "measured", "mass_kg": .05}}
    path = frozen(tmp_path, reference)
    report = score_robosimready(z, case_id=case, benchmark_checkout=tmp_path)
    assert report["geometry"]["measured_size_m"] == pytest.approx([2, 1, 0])
    assert report["geometry"]["mean_relative_size_error"] == pytest.approx(.125)
    assert report["geometry"]["mass_relative_error"] == pytest.approx(.2)
    assert report["shape"]["status"] == report["within_run_deformability"]["status"] == "unmeasured"
    assert report["package_sha256"] == hashlib.sha256(z.read_bytes()).hexdigest()
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum"):
        score_robosimready(z, case_id=case, benchmark_checkout=tmp_path)


def test_reference_cannot_escape_case_and_manifests_must_agree(tmp_path):
    z = package(tmp_path / "sheet.zip")
    external = tmp_path / "manifest.json"
    external.write_text(json.dumps({"objects": [{"id": "object", "label": "other", "body_names": ["sheet"]}]}))
    with pytest.raises(ValueError, match="manifests disagree"):
        read_material(z, external)
    case = "input_2d_001"
    frozen(tmp_path, {"case_id": case, "size": {"size_m": [2, 1, 0], "kind": "estimated"},
                      "shape": {"file": "../outside.obj", "sha256": "0" * 64}})
    with pytest.raises(ValueError, match="escapes"):
        score_robosimready(z, case_id=case, benchmark_checkout=tmp_path)
    with pytest.raises(ValueError, match="case"):
        score_robosimready(z, case_id="../other", benchmark_checkout=tmp_path)


def test_legacy_identity_is_explicit_and_cannot_override_a_manifest(tmp_path):
    full = package(tmp_path / "full.zip")
    with pytest.raises(ValueError, match="expected body"):
        read_material(full, expected_body="other")
    legacy = tmp_path / "legacy.zip"
    with ZipFile(full) as source, ZipFile(legacy, "w") as target:
        jbeam = "vehicles/sheet/sheet.jbeam"
        target.writestr(jbeam, source.read(jbeam))
    with pytest.raises(ValueError, match="objects.json"):
        read_material(legacy)
    assert read_material(legacy, expected_body="sheet")["body"] == "sheet"
    with pytest.raises(ValueError, match="identifier"):
        read_material(legacy, expected_body="../outside")


def test_frozen_mesh_and_cloud_readers():
    raw = b"v 0 0 0\nv 1 0 0\nv 1 0 1\nv 0 0 1\nf -4 -3 -2 -1\n"
    observed = _reference_points(Path("sheet.obj"), raw)
    expected = _sample(np.asarray([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]), np.asarray([[0, 1, 2], [0, 2, 3]]))
    np.testing.assert_equal(observed, expected)
    header = b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
    xyz = np.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype="<f4")
    np.testing.assert_equal(_reference_points(Path("ref.ply"), header + xyz.tobytes()), xyz)
    with pytest.raises(ValueError):
        _reference_points(Path("ref.ply"), header + xyz.tobytes()[:-1])


def test_surface_registration_preserves_scale_and_is_invariant_to_pose():
    rng = np.random.default_rng(21)
    points = rng.normal(size=(70, 3)) * [.1, .05, .025]
    rotated = points[:, [2, 0, 1]] + [2, 3, 4]
    score = _shape_score(points, rotated)
    assert score["chamfer_m"] < 1e-12 and score["f_score"] == 1
    scaled = _shape_score(points * 1.5, rotated)
    assert scaled["chamfer_m"] > .005 and scaled["chamfer_scale_free_m"] < 1e-12


def test_trace_removes_rigid_pose_but_detects_shape_change_and_missing_samples(tmp_path):
    z = package(tmp_path / "sheet.zip")
    m = read_material(z)
    initial = {"nodes": m["nodes"], "sim_time": 3., "contact": {"object_actor": 2}, "node_count": 5, "beam_count": 4}
    samples = []
    for i in range(1, 281):
        t = 3. + i * .05
        moved = {n: [y + 2, -x, z] for n, (x, y, z) in m["nodes"].items()}
        samples.append({"state": {"sim_mode": "stepped", "physics_steps": 6000 + i * 100, "sim_time": t},
                        "body": {"sim_time": t, "contact": {"object_actor": 2}, "nodes": moved}})
    report = {"schema": "openbeam.so101-native-grasp/1", "run_completed": True, "object": "sheet.jbeam",
              "robot": 1, "package_sha256": m["package_sha256"], "physics_step_s": .0005, "control_hz": 20,
              "initial_object": initial, "initial_clock": {"physics_steps": 6000}, "samples": samples,
              "content_check": {"actual_nodes": 5, "actual_beams": 4},
              "tissue_action": "supported_squeeze_release"}
    path = tmp_path / "grasp.json"
    path.write_text(json.dumps(report))
    assert _motion(m, path)["peak_nrr"] < 1e-12
    samples[2]["body"]["nodes"]["c"][2] = .9
    path.write_text(json.dumps(report))
    scores = _motion(m, path)
    assert scores["peak_nrr_m"] > .2 and scores["peak_time_s"] == pytest.approx(.15)
    samples[2]["state"]["physics_steps"] -= 1
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="clock"):
        _motion(m, path)
    report["package_sha256"] = "0" * 64
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="exact actor and package"):
        _motion(m, path)
