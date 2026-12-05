# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Compare a single free deformable's authored rest data across MJCF and OpenUSD."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PureWindowsPath
import xml.etree.ElementTree as ET

import numpy as np


def _rows(text, width, kind):
    try:
        data = np.asarray([kind(value) for value in (text or "").split()], dtype=kind)
    except OverflowError as exc:
        raise ValueError("direct-flex array contains an unrepresentable value") from exc
    if not data.size or data.size % width or not np.isfinite(data).all():
        raise ValueError("invalid direct-flex coordinate or index array")
    return data.reshape(-1, width)


def _vector(text, width):
    rows = _rows(text, width, float)
    if len(rows) != 1:
        raise ValueError(f"expected exactly {width} finite components")
    return rows[0]


def _identity_frame(element, allowed):
    if set(element.attrib) - allowed - {"quat"}:
        raise ValueError("unsupported transform or attribute on an explicit flex vertex body")
    if "quat" in element.attrib and not np.array_equal(_vector(element.get("quat"), 4), [1, 0, 0, 0]):
        raise ValueError("explicit flex vertex bodies require identity frames")


def _validate_flex_texture(root, flex, vertex_count):
    assets = root.findall("asset")
    if not assets and not {"texcoord", "material"}.intersection(flex.attrib):
        return
    if len(assets) != 1 or sorted(n.tag for n in assets[0]) != ["material", "texture"]:
        raise ValueError("textured flex requires one material and one texture")
    material = assets[0].find("material")
    texture = assets[0].find("texture")
    if (len(material) or len(texture) or not material.get("name") or not texture.get("name")
            or material.get("name") != flex.get("material")
            or texture.get("name") != material.get("texture")
            or set(texture.attrib) - {"name", "type", "file", "hflip", "vflip", "colorspace"}
            or texture.get("type") != "2d"):
        raise ValueError("flex must reference the named material and its 2D texture")
    image = PureWindowsPath(texture.get("file", ""))
    if not image.name or image.anchor or ".." in image.parts or ":" in str(image):
        raise ValueError("flex texture must name a package-relative image")
    if len(_rows(flex.get("texcoord"), 2, float)) != vertex_count:
        raise ValueError("textured flex requires one UV pair per vertex")


def _explicit_tet_vertices(root, flex):
    world = root.find("worldbody")
    deformable = root.find("deformable")
    if (world is None or deformable is None or flex is not deformable.find("flex")
            or len(root.findall("worldbody")) != 1 or len(root.findall("deformable")) != 1
            or world.attrib or any(child.tag != "body" for child in world) or deformable.attrib or len(deformable) != 1):
        raise ValueError("reference requires one standalone tetrahedral flex attached to direct world bodies")
    if (any(child.tag not in {"worldbody", "deformable", "option", "compiler", "asset"} for child in root)
            or any(set(c.attrib) - {"angle", "autolimits"} for c in root.findall("compiler"))):
        raise ValueError("explicit flex reference must preserve authored vertex body masses and unconstrained slides")
    if (flex.get("dim") != "3"
            or set(flex.attrib) - {"name", "dim", "body", "vertex", "element", "dof", "radius",
                                   "rgba", "group", "flatskin", "material", "texcoord"}
            or flex.get("dof", "full") != "full"
            or any(c.tag not in {"elasticity", "contact"} for c in flex) or len(flex.findall("contact")) > 1):
        raise ValueError("reference requires one standalone full-DOF tetrahedral flex")

    names = flex.get("body", "").split()
    bodies = {b.get("name"): b for b in root.findall("./worldbody/body")}
    if (not names or len(set(names)) != len(names) or set(names) != set(bodies)
            or len(root.findall(".//body")) != len(names)):
        raise ValueError("each flex vertex must reference a distinct, named, direct world body")
    _validate_flex_texture(root, flex, len(names))
    if "vertex" in flex.attrib:
        offsets = _rows(flex.get("vertex"), 3, float)
        if offsets.shape != (len(names), 3) or np.any(offsets):
            raise ValueError("explicit flex vertex offsets must be zero for every vertex")

    points, masses = [], []
    joint_names = set()
    for name in names:
        body = bodies[name]
        _identity_frame(body, {"name", "pos"})
        points.append(_vector(body.get("pos"), 3))
        joints = body.findall("joint")
        inertia = body.find("inertial")
        if len(joints) != 3 or inertia is None or len(body) != 4:
            raise ValueError("every vertex body requires one inertial and three free XYZ slides")
        _identity_frame(inertia, {"mass", "pos", "diaginertia"})
        diagonal = _vector(inertia.get("diaginertia"), 3)
        mass = float(inertia.get("mass", "nan"))
        if (np.any(_vector(inertia.get("pos"), 3)) or not np.isfinite(mass) or mass <= 0
                or diagonal.min() <= 0 or diagonal.max() > np.sort(diagonal)[:2].sum()):
            raise ValueError("explicit vertex inertials require centered, positive physical masses and inertias")
        masses.append(mass)
        for joint, axis in zip(joints, np.eye(3)):
            if (joint.get("type") != "slide" or joint.get("limited", "false") != "false"
                    or set(joint.attrib) - {"name", "type", "axis", "pos", "limited"}
                    or np.any(_vector(joint.get("pos", "0 0 0"), 3))
                    or not np.array_equal(_vector(joint.get("axis"), 3), axis)):
                raise ValueError("explicit vertex joints must be unrestricted XYZ slides")
            if "name" in joint.attrib:
                if not joint.get("name") or joint.get("name") in joint_names:
                    raise ValueError("explicit slide joint names must be unique")
                joint_names.add(joint.get("name"))
    return np.asarray(points), np.asarray(masses)


def _reference(raw):
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("invalid reference MJCF") from exc
    flexes = root.findall(".//flexcomp") + root.findall(".//flex")
    if (root.tag != "mujoco" or len(flexes) != 1 or root.find("default") is not None
            or root.find(".//include") is not None):
        raise ValueError("reference requires one standalone, explicitly authored flex")
    flex = flexes[0]
    vertex_masses = None
    if flex.tag == "flexcomp":
        if (flex is not root.find("./worldbody/flexcomp") or flex.get("type") != "direct"
                or flex.get("dim") not in ("2", "3") or flex.find("pin") is not None
                or any(k in flex.attrib for k in ("pos", "quat", "axisangle", "euler", "xyaxes", "zaxis", "scale", "class"))):
            raise ValueError("reference requires a free direct flex in explicit world coordinates")
        points = _rows(flex.get("point"), 3, float)
        mass = flex.get("mass")
    else:
        points, vertex_masses = _explicit_tet_vertices(root, flex)
        mass = vertex_masses.sum()
    dim = int(flex.get("dim"))
    elements = _rows(flex.get("element"), dim + 1, int)
    if elements.min() < 0 or elements.max() >= len(points):
        raise ValueError("reference element index is outside the point array")
    elasticity = flex.find("elasticity")
    if elasticity is None or len(flex.findall("elasticity")) != 1:
        raise ValueError("reference requires one explicit elasticity declaration")
    params = {"mass_kg": mass, "young_pa": elasticity.get("young"),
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
    if not np.isfinite(params["density_kg_m3"]) or params["density_kg_m3"] <= 0:
        raise ValueError("reference requires a finite positive material density")
    mass_model = {"kind": "direct_flex_total_mass", "vertex_masses_verified_in_mjcf": False}
    if vertex_masses is not None:
        if len(np.unique(np.sort(elements, axis=1), axis=0)) != len(elements):
            raise ValueError("explicit flex contains duplicate tetrahedra")
        incident_volume = np.zeros(len(points))
        np.add.at(incident_volume, elements.ravel(), np.repeat(measure / 4, 4))
        integrated = incident_volume * params["density_kg_m3"]
        if np.any(integrated <= 0) or not np.allclose(vertex_masses, integrated, rtol=1e-6, atol=0):
            raise ValueError("vertex masses must equal density times one quarter of each incident tetrahedron's volume")
        mass_model = {"kind": "volume_lumped_tetrahedra", "vertex_masses_verified_in_mjcf": True,
                      "max_relative_vertex_mass_error": float(np.max(np.abs(vertex_masses - integrated) / integrated))}
    return dim, points, elements, params, mass_model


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
    dim, source_points, source_elements, expected, mass_model = _reference(ref_raw)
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
            "source_mass_model": mass_model, "usd_vertex_masses_compared": False, "runtime_dynamics_measured": False}
