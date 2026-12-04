# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest

from openbeam_v2e.score import score_run


def paired_files(folder, dim):
    pytest.importorskip("physx_usd_schemas")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    out = folder/"package"
    out.mkdir()
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    if dim == 3:
        points.append((0, 0, 1))
    indices = tuple(range(len(points)))
    thick_attr = ' thickness=".02"' if dim == 2 else ""
    reference = folder/"scene.xml"
    reference.write_text(f'<mujoco><worldbody><flexcomp type="direct" dim="{dim}" mass=".2" '
                         f'point="{" ".join(str(v) for pt in points for v in pt)}" '
                         f'element="{" ".join(map(str, indices))}">'
                         f'<elasticity young="2500" poisson=".3"{thick_attr}/></flexcomp></worldbody></mujoco>')
    stage = Usd.Stage.CreateNew(str(out/"scene.usda"))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    UsdGeom.Xform.Define(stage, "/World/Object")
    path = "/World/Object/Material"
    if dim == 2:
        geom = UsdGeom.Mesh.Define(stage, path)
        geom.CreateFaceVertexCountsAttr([3])
        geom.CreateFaceVertexIndicesAttr(list(indices))
        api, rest = "OmniPhysicsSurfaceDeformableSimAPI", "restTriVtxIndices"
    else:
        geom = UsdGeom.TetMesh.Define(stage, path)
        geom.CreateTetVertexIndicesAttr([indices])
        api, rest = "OmniPhysicsVolumeDeformableSimAPI", "restTetVtxIndices"
    geom.CreatePointsAttr(points)
    prim = geom.GetPrim()
    for schema in (api, "OmniPhysicsDeformableBodyAPI"):
        assert prim.ApplyAPI(schema)
    prim.GetAttribute("omniphysics:"+rest).Set([indices])
    prim.GetAttribute("omniphysics:restShapePoints").Set(points)
    prim.GetAttribute("omniphysics:mass").Set(.2)
    material = UsdShade.Material.Define(stage, "/World/Object/Looks/Test")
    mat = material.GetPrim()
    for schema in ("OmniPhysicsDeformableMaterialAPI", "OmniPhysicsBaseMaterialAPI"):
        assert mat.ApplyAPI(schema)
    for key, value in (("youngsModulus", 2500), ("poissonsRatio", .3), ("density", 20 if dim == 2 else 1.2)):
        mat.GetAttribute("omniphysics:"+key).Set(value)
    if dim == 2:
        assert mat.ApplyAPI("OmniPhysicsSurfaceDeformableMaterialAPI")
        mat.GetAttribute("omniphysics:surfaceThickness").Set(.02)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
    stage.GetRootLayer().Save()
    (out/"meta.json").write_text(json.dumps({"object_asset_contract": {
        "material_nodes": {"node_count": len(points), "total_mass_kg": .2}}}))
    return out, reference


@pytest.mark.parametrize("dim", [2, 3])
def test_paired_rest_data_matches_and_changed_constants_fail(tmp_path, dim):
    package, source = paired_files(tmp_path, dim)
    dest = tmp_path/"score.json"
    report = score_run(package, profile="deformable-interop", benchmark_data=source, out=dest)
    assert json.loads(dest.read_text()) == report
    assert report["passed"] and report["source_dimension"] == dim
    assert report["max_vertex_distance_m"] == 0 and not report["runtime_dynamics_measured"]
    assert report["sha256"]["source_mjcf"] == hashlib.sha256(source.read_bytes()).hexdigest()
    source.write_text(source.read_text().replace('young="2500"', 'young="2000"').replace('mass=".2"', 'mass=".1"'))
    changed = score_run(package, profile="deformable-interop", benchmark_data=source)
    assert not changed["passed"]
    assert not changed["physical_parameters"]["young_pa"]["matches"]
    assert not changed["physical_parameters"]["density_kg_m3"]["matches"]
    assert changed["physical_parameters"]["poisson_ratio"]["matches"]


def test_geometry_drift_is_measured_and_unknown_declarations_fail(tmp_path):
    package, source = paired_files(tmp_path, 3)
    source.write_text(source.read_text().replace('0 0 1"', '0 0 1.1"'))
    (package/"meta.json").write_text('{"object_asset_contract": null}')
    r = score_run(package, profile="deformable-interop", benchmark_data=source)
    assert not r["passed"] and not r["checks"]["manifest_total_mass"]
    assert r["max_vertex_distance_m"] == pytest.approx(.1)
    assert r["mean_vertex_distance_m"] == pytest.approx(.025)


def test_external_layers_rejected_before_composition(tmp_path):
    package, source = paired_files(tmp_path, 2)
    (package/"scene.usda").write_text('#usda 1.0\n(\n subLayers = [@external.usda@]\n)\n')
    with pytest.raises(ValueError, match="external asset"):
        score_run(package, profile="deformable-interop", benchmark_data=source)


def test_reference_required_before_reading_a_stage(tmp_path):
    with pytest.raises(ValueError, match="source MJCF"):
        score_run(tmp_path, profile="deformable-interop")
