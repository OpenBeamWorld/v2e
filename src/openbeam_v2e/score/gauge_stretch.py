# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Measure deformation against a GAUGE foam-stretching trial with a prescribed fixture."""
from __future__ import annotations

import hashlib
import io
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from scipy.spatial.transform import Rotation


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _bound_file(root, name, digest):
    path = (root / name).resolve()
    _require(path.is_relative_to(root.resolve()) and path.is_file(), f"missing or external evidence: {name}")
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == digest, f"SHA-256 mismatch: {name}")
    return raw


def _xyz(record, axes="xyz"):
    coords = np.column_stack([record[key] for key in axes]).astype(float)
    _require(np.isfinite(coords).all(), "reference contains a missing or nonfinite observation")
    return coords


def _volumes(xyz, tets):
    corners = xyz[..., tets, :]
    return np.linalg.det(corners[..., 1:, :] - corners[..., :1, :])


def _surface_tracks(rest, tets, frames, sites):
    """Embed published rest sites in the supplied tetrahedra, then follow those same elements."""
    corners = rest[tets]
    matrices = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
    interpolated = []
    for site in sites:
        weights = np.linalg.solve(matrices, (site - corners[:, 0])[:, :, None])[:, :, 0]
        weights = np.column_stack([1 - weights.sum(axis=1), weights])
        possible = np.flatnonzero(weights.min(axis=1) >= -1e-6)
        _require(len(possible) > 0, "a nominal GAUGE marker lies outside the supplied rest mesh")
        cell = possible[0]
        interpolated.append(np.einsum("tnc,n->tc", frames[:, tets[cell]], weights[cell]))
    return np.stack(interpolated, axis=1)


def _area_change(positions, faces):
    a, b, c = (positions[:, faces[:, i], :] for i in range(3))
    double_area = np.linalg.norm(np.cross(b-a, c-a), axis=2)
    _require(np.all(double_area[0] > 0), "reference or predicted initial marker triangle has zero area")
    return double_area / double_area[0] - 1


def _errors(observed, predicted, faces):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        delta = (predicted - predicted[0]) - (observed - observed[0])
        distances = np.linalg.norm(delta, axis=2) * 1000
        area_error = _area_change(predicted, faces) - _area_change(observed, faces)
        metrics = {"marker_displacement_rmse_mm": float(np.sqrt(np.mean(distances**2))),
                   "final_marker_displacement_rmse_mm": float(np.sqrt(np.mean(distances[-1]**2))),
                   "maximum_marker_displacement_error_mm": float(distances.max()),
                   "rms_triangle_area_change_error_percentage_points": float(100*np.sqrt(np.mean(area_error**2)))}
    _require(all(np.isfinite(value) for value in metrics.values()), "nonfinite marker or surface error")
    return metrics


def _score(receipt_path: Path, dataset: Path) -> dict:
    receipt = json.loads(receipt_path.read_bytes())
    _require(isinstance(receipt, dict) and receipt.get("schema") == "openbeam.gauge-stretch-replay/1",
             "expected openbeam.gauge-stretch-replay/1")
    material, trial = receipt.get("material"), receipt.get("trial")
    _require(material in ("soft", "hard") and type(trial) is int and 1 <= trial <= 20,
             "expected a public soft or hard GAUGE stretching trial from 1 to 20")
    _require(isinstance(receipt.get("backend"), str) and receipt["backend"].strip(), "backend label required")
    metadata = json.loads(_bound_file(dataset, "metadata/deformable/foam stretching.json",
                                      receipt.get("metadata_sha256")))
    reference = json.loads(_bound_file(dataset, f"data/deformable/foam stretching/json/{material}/{trial}.json",
                                       receipt.get("reference_file_sha256")))
    raw = _bound_file(receipt_path.parent, receipt_path.with_suffix(".npz").name, receipt.get("data_sha256"))
    with np.load(io.BytesIO(raw), allow_pickle=False) as mesh:
        rest, tets, frames, origin, times = (mesh[k] for k in ("rest","tets","xyz_m","origin_m","frame_s"))

    coordinates = (rest, frames, origin, times)
    _require(all(a.dtype.kind in "iuf" for a in coordinates), "mesh coordinates and times must be real numbers")
    rest, frames, origin, times = (a.astype(np.float64, copy=False) for a in coordinates)

    _require(reference["translation unit"] == "mm" and reference["FPS"] == 30, "expected millimetres at 30 Hz")
    base = _xyz(reference["base"]) / 1000
    n = len(base)
    _require(n >= 2 and times.shape == (n,) and np.allclose(times, np.arange(n)/30, atol=1e-9, rtol=0),
             "prediction must cover every observed camera frame at its original time")
    _require(rest.ndim == 2 and rest.shape[1] == 3 and frames.shape == (n, *rest.shape)
             and np.isfinite(frames).all() and np.isfinite(rest).all(), "invalid mesh position evidence")
    _require(tets.ndim == 2 and tets.shape[1] == 4 and tets.size and np.issubdtype(tets.dtype,np.integer)
             and tets.min() >= 0 and tets.max() < len(rest), "invalid tetrahedron indices")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        initial_volumes = _volumes(rest, tets)
        _require(np.isfinite(initial_volumes).all() and np.all(initial_volumes > 0),
                 "rest tetrahedra must have finite positive signed volumes")
        volume_ratios = _volumes(frames, tets) / initial_volumes
    _require(np.isfinite(volume_ratios).all(), "nonfinite predicted tetrahedron volume ratio")
    min_ratio = float(np.min(volume_ratios))
    _require(min_ratio > 0, "predicted tetrahedron folded in a recorded state")
    _require(receipt.get("solver_warnings") == {}, "a successful solver-warning receipt is required")

    source_sites = np.asarray(metadata["markers"]["translation"], float)
    _require(source_sites.shape == (28,3) and np.isfinite(source_sites).all(), "expected 28 GAUGE rest markers")
    names = [f"marker-{i:02d}" for i in range(1,29)]
    _require(set(reference["foam"]) == set(names), "incomplete GAUGE marker inventory")
    tracks = np.stack([_xyz(reference["foam"][m]) for m in names], axis=1)/1000
    _require(tracks.shape == (n,28,3), "marker and fixture frame counts differ")
    distances = cdist(source_sites, tracks[0])
    rows, cols = linear_sum_assignment(distances)
    max_match = float(distances[rows,cols].max())
    _require(max_match < np.min(pdist(source_sites))/2, "initial marker correspondence is ambiguous")
    observed = tracks[:, cols]
    faces = np.asarray(metadata["markers"]["faces"])
    _require(faces.ndim == 2 and faces.shape[1] == 3 and faces.size and
             np.issubdtype(faces.dtype, np.integer) and faces.min() >= 0 and faces.max() < 28,
             "invalid published marker faces")
    unique_faces = np.unique(np.sort(faces,axis=1),axis=0)

    centre = np.asarray(metadata["tasks"]["default"]["translation"]["foam"], float)
    expected_origin = centre - [0,0,0.1]
    _require(origin.shape == (3,) and np.allclose(origin,expected_origin,atol=1e-7,rtol=0)
             and np.allclose(rest.min(axis=0), [-.025,-.025,0], atol=1e-7,rtol=0)
             and np.allclose(rest.max(axis=0), [.025,.025,.2], atol=1e-7,rtol=0), "wrong specimen extent or lab origin")
    quats = _xyz(reference["base"], ["qx","qy","qz","qw"])
    _require(quats.shape == (n,4) and np.allclose(np.linalg.norm(quats,axis=1),1,atol=.001,rtol=0),
             "invalid observed fixture rotation")
    rotations = Rotation.from_quat(quats)
    rotation = (rotations * rotations[0].inv()).as_matrix()

    def driver(points):
        return np.einsum("tij,nj->tni", rotation, points-base[0]) + base[:,None]

    fixed = np.isclose(rest[:,2],0,rtol=0,atol=1e-7)
    top = np.isclose(rest[:,2],.2,rtol=0,atol=1e-7)
    lower_error = np.linalg.norm(frames[:,fixed]-rest[fixed],axis=2).max()
    upper_error = np.linalg.norm(frames[:,top]+origin-driver(rest[top]+origin),axis=2).max()
    _require(max(lower_error,upper_error) <= 1e-6, "recorded mesh does not reproduce the measured fixture drive")
    simulated = _surface_tracks(rest, tets, frames, source_sites-origin)
    points_on_top = source_sites.copy()
    points_on_top[:,2] = origin[2]+.2
    fraction = (source_sites[:,2]-origin[2])/.2
    affine = source_sites + (driver(points_on_top)-points_on_top)*fraction[None,:,None]
    stationary = np.broadcast_to(source_sites, observed.shape)
    pinned = json.loads(files(__package__).joinpath("gauge_stretch_refs.json").read_text(encoding="utf-8"))
    source_matches = (receipt["metadata_sha256"] == pinned["metadata_sha256"]
                      and receipt["reference_file_sha256"] == pinned["trial_sha256"][material][trial-1])
    return {"schema": "v2e.gauge-stretch/1", "reported_backend": receipt["backend"], "material": material,
            "public_reference_revision": pinned["revision"] if source_matches else None,
            "trial": trial, "frames": n, "markers": len(names), "unique_marker_faces": len(unique_faces),
            "published_marker_face_rows": len(faces), "maximum_initial_match_mm": max_match*1000,
            "source_marker_for_nominal_site": [names[i] for i in cols], "minimum_sampled_volume_ratio": min_ratio,
            "maximum_fixture_error_mm": float(1000*max(lower_error,upper_error)),
            "model": _errors(observed, simulated, unique_faces),
            "stationary_control": _errors(observed, stationary, unique_faces),
            "affine_control": _errors(observed, affine, unique_faces),
            "input_sha256": {key: receipt[key] for key in ("metadata_sha256","reference_file_sha256","data_sha256")}}


def score_gauge_stretch(receipt_path: Path, dataset: Path) -> dict:
    """Compare a recorded tetrahedral mesh with the separately supplied GAUGE measurements."""
    try:
        return _score(receipt_path, dataset)
    except (KeyError, IndexError, TypeError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"incomplete or invalid GAUGE fixture evidence: {exc}") from exc
