# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Independent rigidly rotated cell and negative controls for native Gaussian scoring."""
import hashlib
import itertools
import json
from zipfile import ZipFile

import numpy as np
import pytest

from openbeam_v2e.score import score_run


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_case(folder, *, density=(2, 1, 1), hidden=False, broken=0, shaped=False, declare=True):
    export = folder / "splats"
    export.mkdir()
    source = folder / "grasp.json"
    package = folder / "foam.zip"
    xyz = list(itertools.product(range(2), repeat=3))
    names = ["f%d%d%d" % v for v in xyz]
    dimensions = np.array([.02, .03, .04])
    rest = dict(zip(names, (np.array(xyz) * dimensions).tolist()))
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    translation = np.array([.15, -.05, .3])
    observed = {n: (rotation @ p + translation).tolist() for n, p in rest.items()}
    spec = {"shape_xyz": [1, 1, 1]}
    if shaped:
        # Non-affine rest shape. The recorded frame relaxes to the independently
        # calculated rectangular shape used to construct the PLY below.
        rest["f111"][0] = .026
        if declare:
            spec["rest_nodes_m"] = [list(rest[f"f{x}{y}{z}"]) for z, y, x in xyz]
            spec["rest_nodes_m"][-1][0] = .026004  # rounds to the authored 26 mm
    edges = [[na, nb] for (ia, na), (ib, nb) in itertools.combinations(zip(xyz, names), 2)
             if sum(abs(x-y) for x, y in zip(ia, ib)) == 1]
    part = {"slotType": "main", "nodes": [["id", "posX", "posY", "posZ"], {"nodeWeight": .01},
                                          *[[name, *p] for name, p in rest.items()]],
            "beams": [["id1:", "id2:"], *edges], "triangles": [["id1:", "id2:", "id3:"], ["f000", "f100", "f010"]]}
    material = json.dumps(spec).encode()
    material_hash = hashlib.sha256(material).hexdigest()
    with ZipFile(package, "w") as archive:
        archive.writestr("vehicles/so101_foam/tissue_material.json", material)
        archive.writestr("vehicles/so101_foam/so101_foam.jbeam", json.dumps({"so101_foam": part}))
    initial = {"broken_beams": 0, "arm_broken_beams": 0, "node_count": 8, "beam_count": len(edges), "nodes": rest}
    clock = {"physics_steps": 100, "physics_step": 100, "physics_time": .05, "sim_time": .05}
    state = {"physics_steps": 200, "physics_step": 200, "physics_time": .1, "sim_time": .1, "sim_mode": "stepped"}
    body = {**initial, "broken_beams": broken, "sim_time": .1, "nodes": observed}
    source.write_text(json.dumps({"schema": "openbeam.so101-native-grasp/1", "package_sha256": digest(package),
                      "object": "so101_foam.jbeam", "tissue": {"material_map_sha256": material_hash}, "control_hz": 20,
                      "physics_step_s": .0005, "source_nodes_m": rest, "initial_object": initial, "initial_clock": clock,
                      "samples": [{"phase": "hold", "body": body, "state": state}]}))
    coords = (np.array(list(itertools.product(*[range(n) for n in density]))) + .5) * dimensions / density
    vertices = np.zeros((0 if hidden else len(coords), 17), dtype="<f4")
    if not hidden:
        vertices[:, :3] = coords @ rotation.T + translation
        vertices[:, 10:13] = np.log(dimensions / density / np.sqrt(12))
        vertices[:, 13:] = [2**-.5, 0., 0., 2**-.5]
    fields = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(vertices)}", *["property float "+k for k in fields], "end_header"]
    ply = export / "frame-000000.ply"
    ply.write_bytes(("\n".join(header)+"\n").encode() + vertices.tobytes())
    frame = {"index": 0, "phase": "hold", "file": ply.name, "sha256": digest(ply), "splats": len(vertices),
             "omitted_cells": [{"cell_xyz": [0, 0, 0]}] if hidden else [], "actor_broken_beams": broken,
             "named_broken_beams": [], "named_beam_tracking": False, **{k: state[k] for k in clock}}
    manifest = {"schema": "boars.tissue-splats/2", "package_sha256": digest(package), "grasp_report_sha256": digest(source),
                "material_map_sha256": material_hash, "units": "m", "axes": "SO101 arm-base frame: X forward, Y left, Z up",
                "sh_degree": 0, "physics_step_s": .0005, "capture_hz": 20, "sample_count": 1, "initial_clock": clock,
                "shape_xyz": [1, 1, 1], "samples_per_cell_xyz": list(density), "frames": [frame]}
    (export / "manifest.json").write_text(json.dumps(manifest))
    return export, {"profile": "tissue-splats", "benchmark_data": package, "grasp_report": source}


@pytest.mark.parametrize("version", [1, 2])
def test_affine_cell_on_ordinary_score_path(tmp_path, version):
    run, args = make_case(tmp_path, density=(2, 2, 2) if version == 1 else (2, 1, 1))
    if version == 1:
        p = run / "manifest.json"
        manifest = json.loads(p.read_bytes())
        manifest.update(schema="boars.tissue-splats/1", samples_per_cell_axis=2)
        del manifest["samples_per_cell_xyz"]
        p.write_text(json.dumps(manifest))
    output = tmp_path / "saved.json"
    result = score_run(run, out=output, **args)
    assert json.loads(output.read_bytes()) == result
    assert result["status"] == "passed" and result["max_centre_error_m"] < 2e-8
    assert result["max_relative_covariance_error"] < 5e-7
    assert not result["explicit_rest_nodes_verified"]


def test_shaped_cell_uses_named_vertices_and_centre_tangents(tmp_path):
    from openbeam_v2e.score.tissue_splats import _Lattice

    run, args = make_case(tmp_path, shaped=True)
    result = score_run(run, **args)
    assert result["status"] == "passed" and result["explicit_rest_nodes_verified"]
    points = json.loads(args["grasp_report"].read_bytes())["source_nodes_m"]
    lattice = _Lattice([1, 1, 1], [2, 1, 1], points, shaped=True)
    np.testing.assert_allclose(lattice.widths[0], [.0215, np.hypot(.03, .0015), np.hypot(.04, .0015)])


def test_unregistered_warp_still_fails_rectilinear_check(tmp_path):
    run, args = make_case(tmp_path, shaped=True, declare=False)
    with pytest.raises(ValueError, match="rectilinear"):
        score_run(run, **args)


@pytest.mark.parametrize("invalid", ["missing", "count", "reordered", "nonfinite", "bool", "collapsed", "inverted"])
def test_invalid_explicit_rest_declarations_rejected(tmp_path, invalid):
    from openbeam_v2e.score.native_material import _check_rest_nodes

    _, args = make_case(tmp_path, shaped=True)
    nodes = json.loads(args["grasp_report"].read_bytes())["source_nodes_m"]
    with ZipFile(args["benchmark_data"]) as archive:
        spec = json.loads(archive.read("vehicles/so101_foam/tissue_material.json"))
    xyz = spec["rest_nodes_m"]
    if invalid == "missing":
        spec["rest_nodes_m"] = None
    elif invalid == "count":
        xyz.pop()
    elif invalid == "reordered":
        xyz[1], xyz[4] = xyz[4], xyz[1]
    elif invalid in ("nonfinite", "bool"):
        xyz[0][0] = float("inf") if invalid == "nonfinite" else False
    else:
        xyz[-1][2] = .000004 if invalid == "collapsed" else -.01
        nodes["f111"][2] = round(xyz[-1][2], 5)
    with pytest.raises(ValueError, match="rest_nodes_m"):
        _check_rest_nodes(spec, nodes)


@pytest.mark.parametrize(("field", "metric"), [(0, "max_centre_error_m"), (11, "max_relative_covariance_error")])
def test_same_digest_contract_with_wrong_numeric_result(tmp_path, field, metric):
    run, args = make_case(tmp_path)
    ply = run / "frame-000000.ply"
    header, payload = ply.read_bytes().split(b"end_header\n", 1)
    values = np.frombuffer(payload, "<f4").copy()
    values[field] += .01
    ply.write_bytes(header + b"end_header\n" + values.tobytes())
    with pytest.raises(ValueError, match="digest"):
        score_run(run, **args)
    p = run / "manifest.json"
    j = json.loads(p.read_bytes())
    j["frames"][0]["sha256"] = digest(ply)
    p.write_text(json.dumps(j))
    result = score_run(run, **args)
    assert result["status"] == "failed" and result[metric] > .001


@pytest.mark.parametrize(("hidden", "broken", "status"), [(True, 0, "failed"), (True, 1, "unmeasured"), (False, 1, "failed")])
def test_visibility_and_missing_geometry(tmp_path, hidden, broken, status):
    run, args = make_case(tmp_path, hidden=hidden, broken=broken)
    result = score_run(run, **args)
    assert result["status"] == status
    assert (result["max_centre_error_m"] is None) == hidden


def test_declared_sample_must_belong_to_original_clock(tmp_path):
    run, args = make_case(tmp_path)
    p = run / "manifest.json"
    j = json.loads(p.read_bytes())
    j["frames"][0]["physics_step"] += 1
    p.write_text(json.dumps(j))
    with pytest.raises(ValueError, match="clock"):
        score_run(run, **args)


@pytest.mark.parametrize("shaped", [False, True])
def test_visible_inverted_tetrahedron_with_positive_whole_cell_certificate(tmp_path, shaped):
    run, args = make_case(tmp_path, shaped=shaped)
    source = args["grasp_report"]
    original = json.loads(source.read_bytes())
    # For this synthetic cell, the lowest tensor Bernstein coefficient is +0.368,
    # yet a body-diagonal tetrahedron has a signed volume ratio of -0.120.
    unit = np.array([[.6, .2, -.4], [-.4, 0, .8], [0, 1.4, .2], [.2, 1.4, 1.],
                     [1.4, -.6, -.2], [1.2, .2, .8], [1.4, 1.2, .2], [.6, 1.2, 1.6]])
    names = list(original["source_nodes_m"])
    original["samples"][0]["body"]["nodes"] = dict(zip(names, (unit * [.02, .03, .04]).tolist()))
    source.write_text(json.dumps(original))
    manifest = run / "manifest.json"
    j = json.loads(manifest.read_bytes())
    j["grasp_report_sha256"] = digest(source)
    manifest.write_text(json.dumps(j))
    result = score_run(run, **args)
    assert result["status"] == "failed" and result["frames"][0]["unsafe_visible_cells"] == [[0, 0, 0]]
