# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from openbeam_v2e.reconstruct.rigid_rest import settle_inferred_compound

mujoco = pytest.importorskip("mujoco")

SOLID = """<mujoco>
  <worldbody>
    <geom type="plane" size="1 1 .05"/>
    <body name="solid">
      <freejoint/>
      <geom type="box" pos="0 0 .04" size=".015 .024 .04"/>
      <geom type="box" pos=".07 0 .10" size=".085 .024 .02"/>
    </body>
  </worldbody>
</mujoco>"""


def test_overhanging_mass_reaches_consistent_rest_with_unchanged_geometry():
    revised, evidence = settle_inferred_compound(SOLID)
    assert revised is not None
    assert evidence["support_margin_m"] < 0
    assert evidence["original"]["max_rotation_deg"] > 25
    assert evidence["orientation_disagreement_deg"] < 0.01
    assert evidence["corrected"]["max_drift_m"] < 0.001
    assert evidence["corrected"]["penetration_m"] < 0.001
    assert abs(evidence["initial_gap_m"]) < 1e-8
    original = mujoco.MjModel.from_xml_string(SOLID)
    restored = mujoco.MjModel.from_xml_string(revised.decode())
    for key in ("body_mass", "body_inertia", "geom_size", "geom_pos", "geom_friction"):
        np.testing.assert_array_equal(getattr(original, key), getattr(restored, key))
    data = mujoco.MjData(restored)
    mujoco.mj_forward(restored, data)
    np.testing.assert_allclose(data.xipos[1, :2], original.body_ipos[1, :2], atol=1e-10)
    with pytest.raises(ValueError, match="unspecified"):
        settle_inferred_compound(revised.decode())


def test_centred_mass_needs_no_correction():
    revised, evidence = settle_inferred_compound(SOLID.replace(".07 0", "0 0"))
    assert revised is None
    assert evidence["support_margin_m"] > 0
    assert evidence["original"]["supported"]


@pytest.mark.parametrize(("source", "replacement"), [
    ('name="solid"', 'name="solid" quat="1 0 0 0"'),
    ("<freejoint/>", '<joint type="slide"/>'),
    (".07 0 .10", ".07 0 .09"),
    (".07 0 .10", ".07 0 .11"),
    (".07 0 .10", ".10 0 .10"),
    ('type="plane"', 'type="plane" euler="5 0 0"'),
    ('type="box"', 'type="box" contype="0" conaffinity="0"'),
    ("<worldbody>", '<option gravity="0 0 0"/><worldbody>'),
    ("<worldbody>", '<option><flag gravity="disable"/></option><worldbody>'),
    ("<worldbody>", '<option timestep="1e-9"/><worldbody>'),
])
def test_rejects_constrained_disconnected_or_nonphysical_inputs(source, replacement):
    with pytest.raises(ValueError):
        settle_inferred_compound(SOLID.replace(source, replacement))
