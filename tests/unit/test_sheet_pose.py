# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import hashlib
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from openbeam_v2e.reconstruct.sheet_pose import pose_sheet


def sheet_xml(points):
    return (f'<mujoco><option timestep=".0002"/><worldbody><flexcomp type="direct" '
            f'dim="2" dof="full" name="cloth" point="{points}" element="0 1 2 0 2 3" '
            f'pos="2 3 .43" mass=".07" radius=".0015" texcoord="0 0 1 0 1 1 0 1">'
            '<elasticity young="1000000" poisson=".30" damping=".0002" thickness=".00035"/>'
            '<contact friction=".6 .005 .0001"/></flexcomp></worldbody></mujoco>')


def read_points(flex):
    return np.array(flex.get("point").split(), dtype=float).reshape(-1, 3)


@pytest.mark.parametrize("points", [
    "1 0 4  3 0 4  3 0 6  1 0 6",  # vertical
    "1 2 3  3 3 4  2 6 6  0 5 5",  # tilted
    "1 2 3  1 4 3  3 4 3  3 2 3",  # broad face pointing down
])
def test_pose_is_one_proper_rotation_and_preserves_the_asset(tmp_path, points):
    source, target = tmp_path / "source.xml", tmp_path / "posed.xml"
    data = sheet_xml(points).encode()
    source.write_bytes(data)
    proof = pose_sheet(source, target)
    assert source.read_bytes() == data
    assert proof["source_sha256"] == hashlib.sha256(data).hexdigest()
    assert proof["output_sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    original = ET.fromstring(data)
    output = ET.parse(target).getroot()
    old, new = original.find(".//flexcomp"), output.find(".//flexcomp")
    p, q = read_points(old), read_points(new)
    r = np.array(proof["rotation"])
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-14)
    assert np.linalg.det(r) == pytest.approx(1.)
    np.testing.assert_allclose(q - q.mean(0), (p - p.mean(0)) @ r.T, atol=1e-14)
    np.testing.assert_allclose(q.mean(0), p.mean(0), atol=1e-14)
    np.testing.assert_allclose(proof["world_vertex_centroid_m"], p.mean(0) + [2., 3., .43])
    assert np.ptp(q[:, 2]) < 1e-14
    assert np.cross(q[1] - q[0], q[2] - q[0])[2] > 0
    new.set("point", old.get("point"))
    assert ET.tostring(original) == ET.tostring(output)
    repeated = tmp_path / "repeated.xml"
    pose_sheet(target, repeated)
    assert repeated.read_bytes() == target.read_bytes()


def test_face_up_preserves_bytes_and_existing_files(tmp_path):
    source = tmp_path / "old.xml"
    source.write_bytes(sheet_xml("0 0 2 2 0 2 2 2 2 0 2 2").encode())
    target = tmp_path / "posed.xml"
    pose_sheet(source, target)
    assert target.read_bytes() == source.read_bytes()
    for destination in (target, source):
        before = destination.read_bytes()
        with pytest.raises(FileExistsError):
            pose_sheet(source, destination)
        assert destination.read_bytes() == before


@pytest.mark.parametrize(("old", "new"), [
    ('0 2 3" pos', '0 3 2" pos'),                   # a coplanar fold with reversed winding
    ("2 2 0 0 2 0", "2 2 .1 0 2 0"),                # a nonplanar rest surface
    ('element="0 1 2', 'element="0 1 4'),             # invalid vertex index
    ('element="0 1 2', 'element="0 1 1'),             # zero-area face
    ('pos="2 3 .43"', 'quat="1 0 0 0"'),
    ('pos="2 3 .43"', 'scale="2 1 1"'),
    ('type="direct"', 'type="grid"'),
    ('dof="full"', 'dof="radial"'),
    ('dim="2"', 'dim="3"'),
    ("<elasticity", '<pin id="0"/><elasticity'),
    ("<worldbody>", '<worldbody><geom type="plane" size="1 1 .1"/>'),
    ("<worldbody>", '<asset><texture name="albedo" type="2d" file="albedo.png"/></asset><worldbody>'),
    ("<worldbody>", '<include file="other.xml"/><worldbody>'),
    ("<worldbody>", '<default><flexcomp/></default><worldbody>'),
])
def test_unsupported_assets_leave_no_output(tmp_path, old, new):
    source = tmp_path / "source.xml"
    data = sheet_xml("0 0 0 2 0 0 2 2 0 0 2 0")
    assert old in data
    source.write_text(data.replace(old, new), encoding="utf-8")
    target = tmp_path / "posed.xml"
    with pytest.raises(ValueError):
        pose_sheet(source, target)
    assert not target.exists()
