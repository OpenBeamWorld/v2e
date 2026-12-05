# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Measure how faithfully exported Gaussian geometry follows recorded tissue nodes."""
from __future__ import annotations

import hashlib
import itertools
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from .native_material import read_material
from .tissue_actions import bounded, check, count, digest, expected_counts, fracture_history, member, points, read_json

FIELDS = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
CORNERS = np.array(list(itertools.product((0, 1), repeat=3)))
CENTRE_TOLERANCE_M = 1e-6
COVARIANCE_TOLERANCE = 1e-5


def _decode(path, vertex_count, sha256):
    check(path.stat().st_size <= 8192 + 68 * vertex_count, "unexpected PLY size")
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == sha256, "PLY digest differs from manifest")
    header, marker, payload = raw.partition(b"end_header\n")
    check(marker and len(header) <= 8192, "unsupported PLY header")
    lines = [line for line in header.decode("ascii").splitlines() if not line.startswith("comment ")]
    check(lines == ["ply", "format binary_little_endian 1.0", f"element vertex {vertex_count}",
                    *[f"property float {name}" for name in FIELDS]], "unexpected Gaussian PLY layout")
    check(len(payload) == 68 * vertex_count, "incomplete Gaussian vertices")
    values = np.frombuffer(payload, "<f4").reshape(vertex_count, len(FIELDS)).astype(float)
    check(np.isfinite(values).all(), "nonfinite Gaussian parameters")
    if not vertex_count:
        return values[:, :3], np.empty((0, 3, 3))
    quaternion = values[:, 13:]
    check(np.allclose(np.linalg.norm(quaternion, axis=1), 1., atol=1e-6, rtol=0), "invalid splat quaternion")
    rotation = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]]).as_matrix()
    with np.errstate(over="ignore", under="ignore"):
        variance = np.exp(2 * values[:, 10:13])
    check(np.isfinite(variance).all() and (variance > 0).all(), "invalid Gaussian variance")
    covariance = (rotation * variance[:, None, :]) @ rotation.swapaxes(1, 2)
    return values[:, :3], covariance


def _weights(sites):
    return np.where(CORNERS, sites[:, None, :], 1 - sites[:, None, :]).prod(axis=2)


def _gradient_weights(sites):
    # Interpolation is linear in each coordinate. Its exact derivative is the
    # difference between its two endpoint values with the other coordinates fixed.
    derivative = []
    for axis in range(3):
        lo, hi = sites.copy(), sites.copy()
        lo[:, axis], hi[:, axis] = 0., 1.
        derivative.append(_weights(hi) - _weights(lo))
    return np.stack(derivative, axis=-1)


def _tet_volumes(corners):
    # Six simplices through the body diagonal; signed ratios preserve orientation.
    corner_ids = np.array([4, 2, 1])
    ids = [[0, corner_ids[a], corner_ids[a] + corner_ids[b], 7]
           for a, b, _ in itertools.permutations(range(3))]
    t = corners[:, ids]
    return np.linalg.det(t[:, :, 1:] - t[:, :, :1])


class _Lattice:
    def __init__(self, shape, density, rest, *, shaped=False):
        check(len(shape) == 3 and all(type(v) is int and 1 <= v <= 9 for v in shape), "invalid tissue lattice shape")
        check(len(density) == 3 and all(type(v) is int and 1 <= v <= 6 for v in density), "invalid splat density")
        self.cells = [(x, y, z) for z in range(shape[2]) for y in range(shape[1]) for x in range(shape[0])]
        self.names = list(rest)
        index = {n: i for i, n in enumerate(self.names)}
        self.cell_names = [[f"f{x+i}{y+j}{z+k}" for i, j, k in CORNERS] for x, y, z in self.cells]
        check(set(self.names) == {n for cell in self.cell_names for n in cell}, "rest lattice nodes disagree")
        self.ids = np.array([[index[n] for n in cell] for cell in self.cell_names])
        reference = self.corners(rest)
        if shaped:
            # read_material binds these corners to the rounded declaration
            # and verifies all six signed tetrahedra. Each column of J is
            # the tangent to one material axis at the centre of the cell.
            gradient = _gradient_weights(np.full((1, 3), .5))[0]
            jacobians = np.einsum("aj,cak->ckj", gradient, reference)
            self.widths = np.linalg.norm(jacobians, axis=1)
            check(np.isfinite(self.widths).all() and (self.widths > 0).all(), "invalid shaped cell widths")
        else:
            self.widths = reference[:, -1] - reference[:, 0]
            check((self.widths > 0).all() and np.allclose(reference, reference[:, :1] + CORNERS * self.widths[:, None],
                  atol=1e-10, rtol=0), "source mesh must be a rectilinear lattice")
        self.volumes = _tet_volumes(reference)
        check(np.isfinite(self.volumes).all() and (self.volumes != 0).all(), "invalid rest tetrahedra")
        sites = np.array(list(itertools.product(*[(np.arange(n) + .5) / n for n in density])))
        self.weights = _weights(sites)
        self.derivatives = _gradient_weights(sites) / (np.sqrt(12.) * np.asarray(density))
        self.probes = _gradient_weights(np.array(list(itertools.product((0., .5, 1.), repeat=3))))

    def corners(self, positions):
        points(positions, set(self.names))
        return np.asarray([positions[n] for n in self.names], dtype=float)[self.ids]

    def withheld(self, coordinates, broken, unlocalized):
        jacobians = np.einsum("paj,cak->cpkj", self.probes, coordinates) / self.widths[:, None, None]
        coefficients = np.linalg.det(jacobians).reshape(-1, 3, 3, 3)
        for dimension in (1, 2, 3):
            samples = np.moveaxis(coefficients, dimension, 0)
            samples[1] = 2 * samples[1] - .5 * (samples[0] + samples[2])
        unsafe = (coefficients.min(axis=(1, 2, 3)) <= 1e-9) | ((_tet_volumes(coordinates) / self.volumes).min(axis=1) <= 0)
        return {cell for cell, names, fold in zip(self.cells, self.cell_names, unsafe)
                if fold or unlocalized or any(a in names and b in names for a, b in broken)}

    def compare(self, path, frame, coordinates, omitted):
        included = [i for i, cell in enumerate(self.cells) if cell not in omitted]
        n = len(included) * len(self.weights)
        check(count(frame["splats"]) == n, "splat count disagrees with declared cell omissions")
        centre, covariance = _decode(path, n, frame["sha256"])
        if not n:
            return None, None
        cells = coordinates[included]
        expected = (self.weights @ cells).reshape(n, 3)
        factor = np.einsum("saj,cak->cskj", self.derivatives, cells).reshape(n, 3, 3)
        target = factor @ factor.swapaxes(1, 2)
        centre_error = np.linalg.norm(centre - expected, axis=1)
        ref_norm = np.linalg.norm(target, axis=(1, 2))
        check((ref_norm > 0).all(), "rendered a cell with undefined covariance")
        cov_error = np.linalg.norm(covariance - target, axis=(1, 2)) / ref_norm
        return float(centre_error.max()), float(cov_error.max())


def score_tissue_splats(run: Path, package: Path, observation: Path) -> dict:
    """Compare displayed centres, covariances and withheld cells against the exact native run."""
    manifest_path = bounded(run.resolve(), "manifest.json")
    manifest, raw = read_json(manifest_path), read_json(observation)
    asset = read_material(package, expected_body="so101_foam", for_native_run=True)
    try:
        with ZipFile(package) as archive:
            key = "vehicles/so101_foam/tissue_material.json"
            material = member(archive, key)
            material_hash = hashlib.sha256(archive.read(key)).hexdigest()
        check(manifest["schema"] in ("boars.tissue-splats/1", "boars.tissue-splats/2") and
              raw["schema"] == "openbeam.so101-native-grasp/1", "unsupported native splat source")
        check(manifest["axes"] == "SO101 arm-base frame: X forward, Y left, Z up" and manifest["units"] == "m"
              and manifest["sh_degree"] == 0, "unsupported Gaussian axes, units or degree")
        check(manifest["package_sha256"] == raw["package_sha256"] == asset["package_sha256"] and
              raw["object"] == "so101_foam.jbeam" and raw["source_nodes_m"] == asset["nodes"] and
              manifest["material_map_sha256"] == raw["tissue"]["material_map_sha256"] == material_hash and
              manifest["grasp_report_sha256"] == digest(observation), "Gaussian inputs have different source identities")
        samples = raw["samples"]
        check(manifest["shape_xyz"] == material["shape_xyz"] and count(manifest["sample_count"]) == len(samples) and
              manifest["physics_step_s"] == raw["physics_step_s"] == .0005 and
              manifest["capture_hz"] == raw["control_hz"] == 20, "sampling or source lattice disagrees")
        density = [manifest["samples_per_cell_axis"]] * 3 if manifest["schema"].endswith("/1") else manifest["samples_per_cell_xyz"]
        shaped = "rest_nodes_m" in material
        lattice = _Lattice(material["shape_xyz"], density, raw["source_nodes_m"], shaped=shaped)
        # Check the original binding and irreversible break counters over the complete source run.
        fracture_history(raw, asset)
        indices = [count(f["index"]) for f in manifest["frames"]]
        check(indices and indices == sorted(set(indices)) and indices[-1] < len(samples), "invalid exported frame indices")
        initial = raw["initial_clock"]
        check(all(manifest["initial_clock"][k] == initial[k] for k in ("sim_time", "physics_time", "physics_steps", "physics_step")),
              "initial clock differs from original")
        node_count, beam_count = expected_counts(asset)
        previous = initial
        for sample in samples:
            state, body = sample["state"], sample["body"]
            check(state["sim_mode"] == "stepped" and all(count(state[k]) == count(previous[k]) + 100 for k in ("physics_steps", "physics_step"))
                  and abs(state["sim_time"] - previous["sim_time"] - .05) <= 1e-5 and
                  abs(state["physics_time"] - .0005 * state["physics_step"]) <= 1e-7 and
                  abs(body["sim_time"] - state["sim_time"]) <= 1e-6 and
                  (body["node_count"], body["beam_count"]) == (node_count, beam_count), "invalid native sample clock or topology")
            previous = state
        rows = []
        for frame, i in zip(manifest["frames"], indices):
            sample = samples[i]
            check(frame["phase"] == sample["phase"] and all(frame[k] == sample["state"][k] for k in
                  ("physics_step", "physics_time", "physics_steps", "sim_time")), "exported sample identity differs from native clock")
            filename = f"frame-{i:06d}.ply"
            check(frame["file"] == filename, "unexpected PLY frame filename")
            body = sample["body"]
            coords = lattice.corners(body["nodes"])
            named = sorted([index, *sorted((a, b))] for index, a, b, broken in body.get("tissue_beam_state", []) if broken)
            total = count(body["broken_beams"])
            check(len(named) <= total and frame["actor_broken_beams"] == total and frame["named_broken_beams"] == named and
                  frame["named_beam_tracking"] is ("tissue_beam_state" in body), "exported fracture labels differ from native trace")
            expected = lattice.withheld(coords, [v[1:] for v in named], total > len(named))
            declared = [tuple(row["cell_xyz"]) for row in frame["omitted_cells"]]
            check(all(len(v) == 3 and all(type(k) is int for k in v) and v in lattice.cells for v in declared) and
                  len(set(declared)) == len(declared), "invalid omitted cell list")
            actual = set(declared)
            position, covariance = lattice.compare(bounded(run.resolve(), filename), frame, coords, actual)
            rows.append({"index": i, "phase": frame["phase"], "physics_step": frame["physics_step"], "file_sha256": frame["sha256"],
                         "splats": frame["splats"], "expected_omissions": len(expected),
                         "unsafe_visible_cells": [list(cell) for cell in sorted(expected - actual)],
                         "safe_omitted_cells": [list(cell) for cell in sorted(actual - expected)],
                         "max_centre_error_m": position, "max_relative_covariance_error": covariance})
    except (KeyError, TypeError, IndexError, BadZipFile) as exc:
        raise ValueError(f"invalid tissue splat evidence: {exc}") from exc
    centres = [v["max_centre_error_m"] for v in rows if v["splats"]]
    covariances = [v["max_relative_covariance_error"] for v in rows if v["splats"]]
    failed = any(v["unsafe_visible_cells"] or v["safe_omitted_cells"] for v in rows) or any(
        x > CENTRE_TOLERANCE_M for x in centres) or any(x > COVARIANCE_TOLERANCE for x in covariances)
    return {"schema": "v2e.tissue-splats/1", "profile": "tissue-splats", "status": "failed" if failed else "passed" if centres else "unmeasured",
            "scope": "numerical render fidelity to recorded native tissue geometry", "package_sha256": asset["package_sha256"],
            "grasp_report_sha256": manifest["grasp_report_sha256"], "manifest_sha256": digest(manifest_path), "material_map_sha256": material_hash,
            "explicit_rest_nodes_verified": shaped,
            "source_samples": len(samples), "exported_frames": len(rows), "splats_compared": sum(v["splats"] for v in rows),
            "max_centre_error_m": max(centres, default=None), "max_relative_covariance_error": max(covariances, default=None),
            "tolerances": {"centre_m": CENTRE_TOLERANCE_M, "relative_covariance": COVARIANCE_TOLERANCE}, "frames": rows}
