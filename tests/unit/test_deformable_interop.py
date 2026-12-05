# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from openbeam_v2e.score import score_run
from openbeam_v2e.score.deformable_interop import _reference


def paired_files(folder, dim, two_tets=False):
    pytest.importorskip("physx_usd_schemas")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    out = folder/"package"
    out.mkdir()
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    if dim == 3:
        points.append((0, 0, 1))
    elements = [tuple(range(len(points)))]
    if two_tets:
        points.append((0, 0, -2))
        elements.append((0, 2, 1, 4))
    thick_attr = ' thickness=".02"' if dim == 2 else ""
    reference = folder/"scene.xml"
    reference.write_text(f'<mujoco><worldbody><flexcomp type="direct" dim="{dim}" mass=".2" '
                         f'point="{" ".join(str(v) for pt in points for v in pt)}" '
                         f'element="{" ".join(str(i) for tet in elements for i in tet)}">'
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
        geom.CreateFaceVertexIndicesAttr(list(elements[0]))
        api, rest = "OmniPhysicsSurfaceDeformableSimAPI", "restTriVtxIndices"
    else:
        geom = UsdGeom.TetMesh.Define(stage, path)
        geom.CreateTetVertexIndicesAttr(elements)
        api, rest = "OmniPhysicsVolumeDeformableSimAPI", "restTetVtxIndices"
    geom.CreatePointsAttr(points)
    prim = geom.GetPrim()
    for schema in (api, "OmniPhysicsDeformableBodyAPI"):
        assert prim.ApplyAPI(schema)
    prim.GetAttribute("omniphysics:"+rest).Set(elements)
    prim.GetAttribute("omniphysics:restShapePoints").Set(points)
    prim.GetAttribute("omniphysics:mass").Set(.2)
    material = UsdShade.Material.Define(stage, "/World/Object/Looks/Test")
    mat = material.GetPrim()
    for schema in ("OmniPhysicsDeformableMaterialAPI", "OmniPhysicsBaseMaterialAPI"):
        assert mat.ApplyAPI(schema)
    density = .4 if two_tets else 20 if dim == 2 else 1.2
    for key, value in (("youngsModulus", 2500), ("poissonsRatio", .3), ("density", density)):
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


def explicit_tets():
    root = ET.Element("mujoco")
    world = ET.SubElement(root, "worldbody")
    positions = ["0 0 0", "1 0 0", "0 1 0", "0 0 1", "0 0 -2"]
    # The two tetrahedra have volumes 1/6 and 1/3 m³ and density 0.4 kg/m³.
    masses = [.05, .05, .05, 1/60, 1/30]
    for i in reversed(range(5)):  # MJCF flex body order determines correspondence with USD.
        body = ET.SubElement(world, "body", name=f"v{i}", pos=positions[i])
        ET.SubElement(body, "inertial", pos="0 0 0", mass=str(masses[i]), diaginertia=".001 .001 .001")
        for axis in ("1 0 0", "0 1 0", "0 0 1"):
            ET.SubElement(body, "joint", type="slide", axis=axis)
    flex = ET.SubElement(ET.SubElement(root, "deformable"), "flex", name="tissue", dim="3",
                         body="v0 v1 v2 v3 v4", element="0 1 2 3 0 2 1 4")
    ET.SubElement(flex, "elasticity", young="2500", poisson=".3", damping=".001")
    ET.SubElement(flex, "contact", selfcollide="none")
    return root


def test_explicit_tets_compare_authored_rest_data_and_certify_only_source_vertex_masses(tmp_path):
    package, source = paired_files(tmp_path, 3, two_tets=True)
    direct = score_run(package, profile="deformable-interop", benchmark_data=source)
    assert direct["passed"] and not direct["source_mass_model"]["vertex_masses_verified_in_mjcf"]
    root = explicit_tets()
    for offsets in (None, "0 0 0 " * 5):
        if offsets is not None:
            root.find("deformable/flex").set("vertex", offsets)
        source.write_bytes(ET.tostring(root))
        report = score_run(package, profile="deformable-interop", benchmark_data=source)
        assert report["passed"]
        assert report["source_mass_model"]["vertex_masses_verified_in_mjcf"]
        assert report["source_mass_model"]["max_relative_vertex_mass_error"] < 1e-14
        assert not report["usd_vertex_masses_compared"] and not report["runtime_dynamics_measured"]
        assert report["physical_parameters"]["density_kg_m3"]["source"] == pytest.approx(.4)
        assert report["max_vertex_distance_m"] == 0


def test_explicit_tets_compile_to_the_continuum_mass_centroid(tmp_path, monkeypatch):
    mujoco = pytest.importorskip("mujoco")
    monkeypatch.chdir(tmp_path)
    xml = ET.tostring(explicit_tets(), encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    dim, points, elements, material, _ = _reference(xml)
    bodies = model.flex_vertbodyid
    assert dim == 3 and model.nq == 3 * len(points)
    np.testing.assert_array_equal(points, data.flexvert_xpos)
    # MuJoCo normalizes tetrahedral winding when compiling both flex encodings.
    compiled_elements = model.flex_elem.reshape(-1, 4)
    np.testing.assert_array_equal(np.sort(elements, axis=1), np.sort(compiled_elements, axis=1))
    np.testing.assert_allclose(model.body_mass[bodies].sum(), material["mass_kg"])
    center = np.average(data.xipos[bodies], weights=model.body_mass[bodies], axis=0)
    np.testing.assert_allclose(center, [.25, .25, -.25])


@pytest.mark.parametrize(("path", "attribute", "value"), [
    ("deformable/flex", "body", "v0 v1 v1 v3 v4"),
    ("deformable/flex", "body", "v0 v1 world v3 v4"),
    ("deformable/flex", "vertex", "0 0 0"),
    ("deformable/flex", "vertex", "1 0 0 " + "0 0 0 " * 4),
    ("deformable/flex", "element", "0 1 2 3 0 1 2 4"),  # second volume is negative
    ("deformable/flex", "element", "0 1 2 3 0 2 1 4 2 0 1 3"),
    ("deformable/flex", "element", "0 1 2 3 0 2 1 5"),
    ("deformable/flex", "element", "0 1 2 3"),
    ("deformable/flex", "dof", "radial"),
    ("worldbody/body", "quat", "0 1 0 0"),
    ("worldbody/body", "pos", "1 nan 3"),
    ("worldbody/body", "mocap", "true"),
    ("worldbody/body/inertial", "pos", "0 .01 0"),
    ("worldbody/body/inertial", "diaginertia", "5 1 1"),
    ("worldbody/body/inertial", "mass", "-.02"),
    ("worldbody/body/inertial", "mass", "inf"),
    ("worldbody/body/joint", "limited", "true"),
    ("worldbody/body/joint", "axis", "0 1 0"),
    ("worldbody/body/joint", "type", "hinge"),
    ("worldbody/body/joint", "ref", "1"),
])
def test_malformed_or_constrained_explicit_reference_rejected(path, attribute, value):
    root = explicit_tets()
    root.find(path).set(attribute, value)
    with pytest.raises(ValueError):
        _reference(ET.tostring(root))


def textured_tets():
    root = explicit_tets()
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "texture", name="pixels", type="2d", file="surface.png")
    ET.SubElement(assets, "material", name="skin", texture="pixels", specular=".16")
    flex = root.find("deformable/flex")
    flex.set("material", "skin")
    flex.set("texcoord", "0 0 1 0 0 1 .5 .5 .3 .5")
    return root


def test_textured_volume_preserves_verified_rest_coordinates_and_material():
    plain = _reference(ET.tostring(explicit_tets()))
    textured = _reference(ET.tostring(textured_tets()))
    for i in (1, 2):
        np.testing.assert_array_equal(plain[i], textured[i])
    assert plain[3:] == textured[3:]


@pytest.mark.parametrize(("path", "attribute", "value"), [
    ("deformable/flex", "texcoord", "0 0 1 1"),
    ("deformable/flex", "texcoord", "0 0 1 0 nan 1 0 1 0 1"),
    ("deformable/flex", "material", "missing"),
    ("asset/material", "texture", "missing"),
    ("asset/texture", "file", "../outside.png"),
    ("asset/texture", "file", "D:/outside.png"),
])
def test_textured_volume_rejects_invalid_mapping(path, attribute, value):
    root = textured_tets()
    root.find(path).set(attribute, value)
    with pytest.raises(ValueError):
        _reference(ET.tostring(root))


def test_explicit_tets_reject_redistribution_even_with_same_total_mass():
    root = explicit_tets()
    for inertia in root.findall("worldbody/body/inertial"):
        inertia.set("mass", ".04")
    with pytest.raises(ValueError, match="vertex masses must equal density"):
        _reference(ET.tostring(root))


def test_vertex_mass_tolerance_remains_relative_at_small_scales():
    root = explicit_tets()
    for inertia in root.findall("worldbody/body/inertial"):
        inertia.set("mass", str(float(inertia.get("mass")) * 1e-9))
    vertex = root.find("worldbody/body/inertial")
    mass = float(vertex.get("mass"))
    vertex.set("mass", str(mass * (1 + 5e-7)))
    assert _reference(ET.tostring(root))[-1]["vertex_masses_verified_in_mjcf"]
    vertex.set("mass", str(mass * (1 + 5e-6)))
    with pytest.raises(ValueError, match="vertex masses must equal density"):
        _reference(ET.tostring(root))


def test_explicit_tets_reject_a_pinned_vertex_body():
    root = explicit_tets()
    body = root.find("worldbody/body")
    for joint in body.findall("joint"):
        body.remove(joint)
    with pytest.raises(ValueError, match="three free XYZ slides"):
        _reference(ET.tostring(root))


def test_explicit_tets_reject_mixed_flexes_constraints_and_compiler_rescaling():
    for tag, attributes in (("equality", {}), ("compiler", {"settotalmass": "42"})):
        root = explicit_tets()
        ET.SubElement(root, tag, attributes)
        with pytest.raises(ValueError):
            _reference(ET.tostring(root))
    root = explicit_tets()
    ET.SubElement(root.find("worldbody"), "flexcomp", type="direct")
    with pytest.raises(ValueError, match="one standalone"):
        _reference(ET.tostring(root))
    with pytest.raises(ValueError, match="free direct flex"):
        _reference('<mujoco><worldbody><flexcomp type="direct" dim="3"><pin id="0"/></flexcomp></worldbody></mujoco>')
