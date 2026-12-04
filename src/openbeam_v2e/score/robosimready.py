# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Score a native object's geometry against a frozen RoboSimReady deformable reference."""
from __future__ import annotations

import hashlib
import itertools
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial import cKDTree

from openbeam_v2e.schema import jsonio
from openbeam_v2e.score.native_material import read_material
from openbeam_v2e.world.geometry import kabsch


def _sample(points, triangles):
    vertices = points[triangles]
    ab, ac = vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
    area = np.linalg.norm(np.cross(ab, ac), axis=1)
    if not np.isfinite(area).all() or not area.sum() > 0:
        raise ValueError("surface has no finite positive area")
    rng = np.random.default_rng(0)
    chosen = rng.choice(len(area), size=20_000, p=area / area.sum())
    uv = rng.random((2, len(chosen)))
    over = uv.sum(axis=0) > 1.
    uv[:, over] = 1. - uv[:, over]
    return vertices[chosen, 0] + ab[chosen] * uv[0, :, None] + ac[chosen] * uv[1, :, None]


def _reference_points(path, raw):
    if path.suffix == ".obj":
        vertices, triangles = [], []
        for line in raw.decode("utf-8").splitlines():
            values = line.split("#", 1)[0].split()
            if values[:1] == ["v"]:
                vertices.append([float(x) for x in values[1:4]])
            elif values[:1] == ["f"]:
                indices = [int(x.split("/")[0]) for x in values[1:]]
                if any(i == 0 or abs(i) > len(vertices) for i in indices):
                    raise ValueError("invalid OBJ vertex index")
                face = [i - 1 if i > 0 else len(vertices) + i for i in indices]
                triangles.extend((face[0], b, c) for b, c in zip(face[1:], face[2:]))
        if not triangles:
            raise ValueError("reference OBJ contains no triangles")
        return _sample(np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=int))
    if path.suffix != ".ply":
        raise ValueError("expected a PLY cloud or OBJ mesh")
    end = re.search(rb"(?m)^end_header\r?\n", raw[:65536])
    if end is None:
        raise ValueError("reference PLY has no header terminator")
    lines = raw[:end.start()].decode("ascii").splitlines()
    if lines[:2] != ["ply", "format binary_little_endian 1.0"]:
        raise ValueError("expected a binary little-endian PLY cloud")
    vertex_count, fields = None, []
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "ushort": "<u2", "int": "<i4"}
    for line in lines[2:]:
        fieldspec = line.split()
        if fieldspec[:1] == ["element"]:
            if fieldspec[1] != "vertex" or vertex_count is not None:
                raise ValueError("reference PLY must contain a single vertex element")
            vertex_count = int(fieldspec[2])
        elif fieldspec[:1] == ["property"]:
            if len(fieldspec) != 3 or fieldspec[1] not in types:
                raise ValueError("unsupported PLY property")
            fields.append((fieldspec[2], types[fieldspec[1]]))
    dtype = np.dtype(fields)
    if (vertex_count is None or vertex_count < 3 or not {"x", "y", "z"}.issubset(dtype.names or ())
            or end.end() + vertex_count * dtype.itemsize != len(raw)):
        raise ValueError("missing PLY points or coordinates")
    observed = np.frombuffer(raw, dtype=dtype, count=vertex_count, offset=end.end())
    return np.column_stack([observed[c] for c in "xyz"]).astype(float)


def _basis(points):
    axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2]
    return axes * np.sign(np.linalg.det(axes))


def _distances(a, b):
    return cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]


def _align(source, target):
    """Resolve unknown pose with 24 proper principal-axis starts and point-to-point ICP."""
    rng = np.random.default_rng(0)
    sub, ref = [p[rng.choice(len(p), min(len(p), 2000), replace=False)] for p in (source, target)]
    src_axes, dst_axes = _basis(source), _basis(target)
    src_center, dst_center = source.mean(axis=0), target.mean(axis=0)
    coarse_tree = cKDTree(ref)

    def refine(points, candidates, tree, rotation, translation, iterations):
        for _ in range(iterations):
            matches = tree.query(points @ rotation.T + translation)[1]
            rotation, translation, _ = kabsch(points, candidates[matches])
        return rotation, translation

    best_error, best = math.inf, None
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            axes = np.eye(3)[list(order)] * np.array(signs)[:, None]
            if np.linalg.det(axes) < 0:
                continue
            rotation = dst_axes.T @ axes @ src_axes
            rotation, shift = refine(sub, ref, coarse_tree, rotation, dst_center - rotation @ src_center, 12)
            a, b = _distances(sub @ rotation.T + shift, ref)
            error = a.mean() + b.mean()
            if error < best_error:
                best_error, best = error, (rotation, shift)
    rotation, shift = refine(source, target, cKDTree(target), *best, 20)
    return source @ rotation.T + shift


def _shape_score(candidate, target):
    if not np.isfinite(target).all() or np.linalg.matrix_rank(target - target.mean(axis=0)) < 2:
        raise ValueError("reference needs finite points spanning a surface")
    centered, reference = (p - p.mean(axis=0) for p in (candidate, target))
    scale = np.linalg.norm(reference, axis=1).mean() / np.linalg.norm(centered, axis=1).mean()
    diagonal = np.linalg.norm(np.ptp(target, axis=0))
    metrics = {}
    for suffix, points in (("", candidate), ("_scale_free", centered * scale)):
        a, b = _distances(_align(points, target), target)
        chamfer = float((a.mean() + b.mean()) / 2)
        rmse = float(np.sqrt(((a**2).mean() + (b**2).mean()) / 2))
        metrics.update({f"chamfer{suffix}_m": chamfer, f"chamfer{suffix}_relative": chamfer / diagonal,
                        f"rmse{suffix}_m": rmse, f"rmse{suffix}_relative": rmse / diagonal})
        if not suffix:
            precision, recall = (x <= .005 for x in (a, b))
            p, r = precision.mean(), recall.mean()
            metrics.update(f_score=float(2 * p * r / (p + r)) if p + r else 0., f_score_threshold_m=.005)
    return metrics


def _size_score(points, mass, ref):
    size = np.sort(np.ptp(points @ _basis(points).T, axis=0))[::-1]
    target = np.sort(np.asarray(ref["size_m"], dtype=float))[::-1]
    if target.shape != (3,) or not np.isfinite(target).all() or np.any(target < 0) or not target[0] > 0:
        raise ValueError("reference needs three finite nonnegative principal extents")
    positive = target > 0
    difference = abs(size - target)
    relative = difference[positive] / target[positive]
    ref_mass = ref.get("mass_kg")
    if ref_mass is not None and (type(ref_mass) not in (int, float) or not math.isfinite(ref_mass) or ref_mass <= 0):
        raise ValueError("invalid reference mass")
    return {"measured_size_m": size.tolist(), "reference_size_m": target.tolist(),
            "size_absolute_error_m": difference.tolist(), "size_relative_error": relative.tolist(),
            "mean_relative_size_error": float(relative.mean()), "reference_kind": ref["kind"],
            "reference_source": ref.get("source"), "total_mass_kg": mass, "reference_mass_kg": ref_mass,
            "mass_relative_error": abs(mass - ref_mass) / ref_mass if ref_mass is not None else None}


def _motion(material, path):
    raw = Path(path).read_bytes()
    report = jsonio.loads(raw.decode("utf-8"))
    if (report.get("schema") != "openbeam.so101-native-grasp/1" or report.get("run_completed") is not True
            or report.get("object") != material["body"] + ".jbeam"
            or report.get("package_sha256") != material["package_sha256"]
            or report.get("physics_step_s") != .0005 or report.get("control_hz") != 20):
        raise ValueError("completed 2 kHz native grasp evidence for this exact actor and package required")
    action = report.get("tissue_action")
    count = {"supported_squeeze_release": 280, "squeeze_lift_release": 380}.get(action)
    samples = report.get("samples")
    if not count or not isinstance(samples, list) or len(samples) != count:
        raise ValueError("incomplete native material trajectory")
    initial = report["initial_object"]
    counts = material["counts"]
    helper = int(counts["authored_nodes"] >= 9)
    expected_nodes, expected_beams = counts["authored_nodes"] + helper, counts["beams"] + 8 * helper
    loaded = report["content_check"]
    if (loaded.get("actual_nodes") != expected_nodes or loaded.get("actual_beams") != expected_beams
            or initial.get("node_count") != expected_nodes or initial.get("beam_count") != expected_beams):
        raise ValueError("native topology differs from the submitted material")
    actor = initial["contact"]["object_actor"]
    if type(actor) is not int or actor < 0 or actor == report.get("robot"):
        raise ValueError("missing native object identity")
    ticks = report["initial_clock"]["physics_steps"]
    names = list(material["nodes"])
    source = report.get("source_nodes_m")
    if source is not None and source != material["nodes"]:
        raise ValueError("recorded rest geometry differs from package")

    def corresponding(body):
        if set(body["nodes"]) != set(names) or body["contact"]["object_actor"] != actor:
            raise ValueError("native material node identity changed")
        points = np.asarray([body["nodes"][n] for n in names], dtype=float)
        if points.shape != (len(names), 3) or not np.isfinite(points).all():
            raise ValueError("missing finite named 3D positions")
        return points

    rest = corresponding(initial)
    extent = np.ptp(rest, axis=0).max()
    if not extent > 0:
        raise ValueError("settled shape has zero extent")
    residuals = [0.]
    for index, sample in enumerate(samples, 1):
        state, body = sample["state"], sample["body"]
        if (state["physics_steps"] != ticks + index * 100 or state["sim_mode"] != "stepped"
                or not math.isclose(body["sim_time"], state["sim_time"], abs_tol=1e-5)
                or not math.isclose(body["sim_time"] - initial["sim_time"], index * .05, abs_tol=.001)):
            raise ValueError("inconsistent native observation clock")
        points = corresponding(body)
        rotation, shift, _ = kabsch(points, rest)
        residuals.append(float(np.quantile(np.linalg.norm(points @ rotation.T + shift - rest, axis=1), .95)))
    peak = int(np.argmax(residuals))
    return {"status": "computed", "action": action, "samples": len(residuals), "quantile": .95, "scale_m": float(extent),
            "peak_nrr": float(residuals[peak] / extent), "peak_nrr_m": residuals[peak], "peak_time_s": peak * .05,
            "final_nrr": float(residuals[-1] / extent), "grasp_report_sha256": hashlib.sha256(raw).hexdigest()}


def score_robosimready(run: Path, *, case_id: str, benchmark_checkout: Path, benchmark_data: Path | None = None,
                       objects: Path | None = None, grasp_report: Path | None = None) -> dict:
    """Score source dimensions and surface fidelity. Optional motion is measured relative to the initial native shape."""
    if not isinstance(case_id, str) or not re.fullmatch(r"input_[23]d_[0-9]+", case_id):
        raise ValueError("expected a deformable object case such as input_3d_001")
    material = read_material(run, objects, for_native_run=grasp_report is not None)
    checkout = Path(benchmark_checkout).resolve()
    data = Path(benchmark_data).resolve() if benchmark_data else checkout / "data"
    root = (data / "benchmark").resolve()
    catalog = (checkout / "data/benchmark/CHECKSUMS.json").resolve()
    if (not catalog.is_relative_to(checkout) or not root.is_relative_to(data.resolve())
            or (benchmark_data is None and not root.is_relative_to(checkout))):
        raise ValueError("benchmark catalog or data directory escapes its root")
    manifest_bytes = catalog.read_bytes()
    catalog_entries = jsonio.loads(manifest_bytes.decode("utf-8"))
    case = root / "objects" / case_id
    if not case.resolve().is_relative_to(root):
        raise ValueError("case escapes the benchmark data directory")

    def frozen(relative):
        path = (case / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(case.resolve()):
            raise ValueError("reference escapes its case directory")
        key = (Path("objects") / case_id / relative).as_posix()
        if key not in catalog_entries:
            raise ValueError(f"reference file missing from frozen checksum catalog for {key}")
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != catalog_entries.get(key):
            raise ValueError(f"reference differs from frozen checksum for {key}")
        return path, raw, actual

    _, ref_bytes, digest = frozen("groundtruth/reference.json")
    reference = jsonio.loads(ref_bytes.decode("utf-8"))
    if reference.get("case_id") != case_id:
        raise ValueError("reference case identity mismatch")
    points = np.asarray(list(material["nodes"].values()), dtype=float)
    indices = {name: i for i, name in enumerate(material["nodes"])}
    triangles = np.asarray([[indices[n] for n in face] for face in material["triangles"]])
    result = {"schema": "v2e.robosimready-deformable/1", "case_id": case_id, "body": material["body"],
              "package_sha256": material["package_sha256"], "reference_sha256": digest,
              "catalog_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "counts": material["counts"],
              "geometry": _size_score(points, sum(material["masses_kg"].values()), reference["size"]),
              "shape": {"status": "unmeasured", "reason": "no_reference_shape"},
              "within_run_deformability": {"status": "unmeasured", "reason": "no_grasp_report"}}
    entry = reference.get("shape")
    if entry is not None:
        path, raw, shape_digest = frozen(entry["file"])
        if shape_digest != entry["sha256"]:
            raise ValueError("shape SHA-256 differs from the case reference")
        target = _reference_points(path, raw)
        result["shape"] = {"status": "computed", "reference_kind": entry["kind"], "reference_limit": entry["limit"],
                           "reference_sha256": shape_digest, **_shape_score(_sample(points, triangles), target)}
    if grasp_report is not None:
        result["within_run_deformability"] = _motion(material, grasp_report)
    return result
