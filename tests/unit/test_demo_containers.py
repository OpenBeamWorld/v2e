# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from openbeam_v2e.reconstruct import demo_containers


def case(tmp_path, instruction="Put the fork on the right in the cutlery box"):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "instruction.txt").write_text(instruction)
    record = tmp_path / "prior"
    scene = record / "submission"
    scene.mkdir(parents=True)
    (scene / "scene.xml").write_text(
        '<mujoco><option timestep=".002"/><worldbody><geom type="plane" size="1 1 .01"/>'
        '<body name="target" pos=".3 .2 .04" euler="0 0 27"><geom name="original" type="box" '
        'size=".06 .04 .04" density="500" friction=".6 .004 .0002" rgba=".6 .5 .2 1"/></body>'
        '<body name="moved" pos=".3 .2 .15"><freejoint/><geom name="probe" type="sphere" '
        'size=".009" density="420"/></body></worldbody></mujoco>'
    )
    (scene / "objects.json").write_text(json.dumps({"objects": [{"id": "target", "label": "the cutlery box"}]}))
    (record / "geometry.json").write_text(json.dumps({"target": {"shape": "box", "measured_geometry": {"peak_support": .67}}}))
    (record / "observation.json").write_text(json.dumps({"search": {"start": {"centre": [.1, .05, .03]},
                                                                    "end": {"centre": [.301, .2, .03]}}}))
    return inputs, record


def test_transfer_creates_a_physical_aperture_and_preserves_the_envelope(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    inputs, prior = case(tmp_path)
    out = tmp_path / "published"
    before = (prior / "submission/scene.xml").read_bytes()
    result = demo_containers.reconstruct(inputs, prior, out)
    assert result["state"] == "revised"
    assert result["physical"]["finite"]
    assert all(point["passed"] for point in result["physical"]["gauges"])
    np.testing.assert_allclose(result["external_dimensions_m"], [.12, .08, .08])
    assert (prior / "submission/scene.xml").read_bytes() == before
    assert (prior / "submission/objects.json").read_bytes() == (out / "objects.json").read_bytes()
    walls = ET.parse(out / "scene.xml").findall(".//body[@name='target']/geom")
    assert len(walls) == 5
    assert all(w.get("friction") == ".6 .004 .0002" and w.get("density") == "500" for w in walls)
    model = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    data = mujoco.MjData(model)
    for _ in range(500):
        mujoco.mj_step(model, data)
    contacts = [{model.geom(g).name for g in point.geom} for point in data.contact]
    assert {"probe", "target_observed_floor"} in contacts
    assert abs(data.xpos[model.body("moved").id, 2] - (.009 + result["wall_thickness_prior_m"])) < .001


@pytest.mark.parametrize("instruction", [
    "Put the fork on the cutlery box", "Remove the fork from the cutlery box",
    "Put the fork in the pan on the stove", "Put the fork in the sealed cutlery box",
    "Put the fork in the shape sorter", "Put the fork inside a different box",
])
def test_unsupported_roles_retain_the_exact_package(tmp_path, instruction):
    inputs, prior = case(tmp_path, instruction)
    result = demo_containers.reconstruct(inputs, prior, tmp_path / "output")
    assert result["state"] == "original"
    for p in (prior / "submission").iterdir():
        assert p.read_bytes() == (tmp_path / "output" / p.name).read_bytes()


def test_requires_an_observed_transfer_and_cannot_overwrite_source(tmp_path):
    inputs, prior = case(tmp_path)
    (prior / "observation.json").write_text(json.dumps({
        "search": {"start": {"centre": [.3, .2, 0]}, "end": {"centre": [.3, .2, .1]}}}))
    assert demo_containers.reconstruct(inputs, prior, tmp_path / "output")["state"] == "original"
    with pytest.raises(FileExistsError):
        demo_containers.reconstruct(inputs, prior, tmp_path / "output")
    with pytest.raises(ValueError):
        demo_containers.reconstruct(inputs, prior, prior / "nested")
