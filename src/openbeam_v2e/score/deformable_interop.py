# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Compare a single free deformable's authored rest data across MJCF and OpenUSD."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def _rows(text, width, kind):
    data = np.asarray([kind(value) for value in (text or "").split()])
    if not data.size or data.size % width or not np.isfinite(data).all():
        raise ValueError("invalid direct-flex coordinate or index array")
    return data.reshape(-1, width)


def _reference(raw):
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("invalid reference MJCF") from exc
    flexes = root.findall(".//flexcomp")
    if len(flexes) != 1 or flexes[0] is not root.find("./worldbody/flexcomp"):
        raise ValueError("reference requires one standalone direct flex in world coordinates")
    flex = flexes[0]
    if (flex.get("type") != "direct" or flex.get("dim") not in ("2", "3")
            or any(k in flex.attrib for k in ("pos", "quat", "axisangle", "euler", "xyaxes", "zaxis", "scale", "class"))
            or root.find("default") is not None or root.find(".//include") is not None):
        raise ValueError("reference requires explicit direct-flex coordinates and material values")
    dim = int(flex.get("dim"))
    points = _rows(flex.get("point"), 3, float)
    elements = _rows(flex.get("element"), dim + 1, int)
    if elements.min() < 0 or elements.max() >= len(points):
        raise ValueError("reference element index is outside the point array")
    elasticity = flex.find("elasticity")
    if elasticity is None:
        raise ValueError("reference lacks explicit elasticity")
    params = {"mass_kg": flex.get("mass"), "young_pa": elasticity.get("young"),
              "poisson_ratio": elasticity.get("poisson")}
    sides = points[elements[:, 1:]] - points[elements[:, 0], None]
    if dim == 3:
        measure = np.linalg.det(sides) / 6
    else:
        params["thickness_m"] = elasticity.get("thickness")
        measure = np.linalg.norm(np.cross(sides[:, 0], sides[:, 1]), axis=1) / 2
    if any(v is None for v in params.values()):
        raise ValueError("reference material parameters must be explicitly authored")
    params = {k: float(v) for k, v in params.items()}
    if (not np.isfinite(measure).all() or measure.min() <= 0 or
            not all(np.isfinite(x) for x in params.values()) or params["mass_kg"] <= 0 or
            params["young_pa"] <= 0 or not 0 < params["poisson_ratio"] < .5 or params.get("thickness_m", 1) <= 0):
        raise ValueError("reference needs positive rest measure, mass, stiffness and a compressible material")
    params["density_kg_m3"] = params["mass_kg"] / (float(measure.sum()) * params.get("thickness_m", 1))
    return dim, points, elements, params


def score_deformable_interop(package: Path, reference: Path) -> dict:
    """Measure point, element and material transfer using the registered NVIDIA schemas."""
    try:
        import physx_usd_schemas
        from pxr import Sdf, Tf, Usd, UsdGeom, UsdPhysics, UsdShade
    except ImportError as exc:
        raise ValueError("deformable-interop needs usd-core and physx-usd-schemas") from exc
    if not package.is_dir() or {x.name for x in package.iterdir()} != {"scene.usda", "meta.json"}:
        raise ValueError("deformable-interop needs a standalone scene.usda and meta.json package")
    files = [package/"scene.usda", package/"meta.json"]
    if any(p.is_symlink() or not p.is_file() or p.resolve().parent != package.resolve() for p in files):
        raise ValueError("deformable-interop requires regular local package files")
    if not reference.is_file():
        raise ValueError("benchmark_data must be a source MJCF file")
    scene_raw, meta_raw = [p.read_bytes() for p in files]
    ref_raw = reference.read_bytes()
    dim, source_points, source_elements, expected = _reference(ref_raw)
    meta = json.loads(meta_raw)
    if not isinstance(meta, dict):
        raise ValueError("meta.json must contain a manifest object")
    # Parse the root layer before composition. A standalone rest-mesh comparison
    # has no reason to resolve referenced layers, payloads or external clips.
    try:
        layer = Sdf.Layer.CreateAnonymous(".usda")
        if not layer.ImportFromString(scene_raw.decode("utf-8")):
            raise ValueError("could not read scene.usda")
        if layer.GetCompositionAssetDependencies() or layer.GetExternalAssetDependencies() or layer.GetExternalReferences():
            raise ValueError("standalone USD package references an external asset")
        stage = Usd.Stage.Open(layer, load=Usd.Stage.LoadNone)
    except Tf.ErrorException as exc:
        raise ValueError("invalid standalone USDA layer") from exc
    path = "/World/Object/Material"
    prim = stage.GetPrimAtPath(path)
    geometry_type = UsdGeom.Mesh if dim == 2 else UsdGeom.TetMesh
    if not prim or not prim.IsA(geometry_type):
        raise ValueError(f"expected a {geometry_type.__name__} matching the source dimension at {path}")
    shape = geometry_type(prim)
    def array(attr):
        value = attr.Get() if attr and attr.HasAuthoredValue() else None
        return np.asarray(value) if value is not None else np.array([])

    points = array(shape.GetPointsAttr())
    rest = array(prim.GetAttribute("omniphysics:restShapePoints"))
    if dim == 3:
        elements = array(shape.GetTetVertexIndicesAttr())
        rest_indices = "omniphysics:restTetVtxIndices"
    else:
        counts = array(shape.GetFaceVertexCountsAttr())
        flat = array(shape.GetFaceVertexIndicesAttr())
        if counts.size == 0 or not (counts == 3).all() or flat.size != 3 * counts.size:
            raise ValueError("expected a triangular surface matching the direct flex")
        elements = flat.reshape(-1, 3)
        rest_indices = "omniphysics:restTriVtxIndices"
    same_layout = points.shape == source_points.shape and bool(np.isfinite(points).all())
    coordinates = (np.linalg.norm(points.astype(float) - source_points, axis=1) if same_layout else None)
    identity = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    api = "OmniPhysicsSurfaceDeformableSimAPI" if dim == 2 else "OmniPhysicsVolumeDeformableSimAPI"
    binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
    material = binding.GetPrim() if binding else None
    checks = {
        "metric_stage": (UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1
                         and UsdPhysics.GetStageKilogramsPerUnit(stage) == 1),
        "identity_transform": bool(np.array_equal(np.asarray(identity), np.eye(4))),
        "simulation_mesh_schemas": prim.HasAPI("OmniPhysicsDeformableBodyAPI") and prim.HasAPI(api),
        "physics_material_binding": bool(material and material.HasAPI("OmniPhysicsDeformableMaterialAPI")
                                          and (dim == 3 or material.HasAPI("OmniPhysicsSurfaceDeformableMaterialAPI"))),
        "points_match_source_at_usd_precision": bool(same_layout and np.array_equal(points, source_points.astype(np.float32))),
        "rest_points_match_display": bool(points.size and np.array_equal(rest, points)),
        "ordered_element_indices": bool(np.array_equal(elements, source_elements)),
        "rest_indices_match_simulation": bool(elements.size and np.array_equal(elements, array(prim.GetAttribute(rest_indices)))),
    }
    names = {"mass_kg": (prim, "mass"), "young_pa": (material, "youngsModulus"),
             "poisson_ratio": (material, "poissonsRatio"), "density_kg_m3": (material, "density")}
    if dim == 2:
        names["thickness_m"] = (material, "surfaceThickness")
    physical = {}
    for key, (owner, name) in names.items():
        attr = owner.GetAttribute("omniphysics:" + name) if owner else None
        val = attr.Get() if attr and attr.HasAuthoredValue() else None
        stored = float(val) if val is not None and np.isfinite(val) else None
        physical[key] = {"source": expected[key], "usd": stored,
                         "matches": stored is not None and bool(np.isclose(stored, expected[key], rtol=1e-6, atol=0))}
    contract = meta.get("object_asset_contract")
    nodes = contract.get("material_nodes") if isinstance(contract, dict) else None
    nodes = nodes if isinstance(nodes, dict) else {}
    manifest_mass = nodes.get("total_mass_kg")
    checks["manifest_node_count"] = type(nodes.get("node_count")) is int and nodes["node_count"] == len(source_points)
    checks["manifest_total_mass"] = (type(manifest_mass) in (int, float) and physical["mass_kg"]["usd"] is not None
                                     and bool(np.isclose(manifest_mass, physical["mass_kg"]["usd"], rtol=1e-6, atol=0)))
    return {"schema": "v2e.deformable-interop/1", "scope": "authored rest geometry and material transfer",
            "passed": all(checks.values()) and all(v["matches"] for v in physical.values()), "checks": checks,
            "physical_parameters": physical, "source_dimension": dim, "source_vertices": len(source_points),
            "source_elements": len(source_elements), "usd_vertices": len(points), "usd_elements": len(elements),
            "max_vertex_distance_m": float(coordinates.max()) if coordinates is not None else None,
            "mean_vertex_distance_m": float(coordinates.mean()) if coordinates is not None else None,
            "sha256": {key: hashlib.sha256(raw).hexdigest() for key, raw in
                       (("source_mjcf", ref_raw), ("scene_usda", scene_raw), ("meta_json", meta_raw))},
            "openusd_version": list(Usd.GetVersion()), "nvidia_schema_version": physx_usd_schemas.__version__,
            "runtime_dynamics_measured": False}
