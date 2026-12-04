# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""An affine experimental fixture has a known displacement and surface-area change."""
import hashlib
import json

import numpy as np
import pytest

from openbeam_v2e import cli
from openbeam_v2e.agents.tools import AgentContext, call_tool
from openbeam_v2e.score import score_run


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def recording(tmp_path):
    dataset = tmp_path / "source"
    origin = np.array([.4, .3, .05])
    sites = np.array([[.025, y, z] for y in (-.008333, .008333) for z in np.linspace(.025,.175,7)] +
                     [[x, .025, z] for x in (-.008333, .008333) for z in np.linspace(.025,.175,7)])
    meta = {"markers":{"translation": (sites+origin).tolist(), "faces":[[0,1,7],[7,1,0]]},
            "tasks":{"default":{"translation":{"foam": (origin+[0,0,.1]).tolist()}}}}
    meta_digest = _write(dataset / "metadata/deformable/foam stretching.json",meta)
    rest = np.array([[x,y,z] for z in (0,.2) for y in (-.025,.025) for x in (-.025,.025)])
    ring = [1,3,2,6,4,5]
    tets = np.array([[0,a,b,7] for a,b in zip(ring,ring[1:]+ring[:1])])
    stretch = np.array([1.,1.05,1.10])
    frames = np.broadcast_to(rest,(3,8,3)).copy()
    frames[:,:,2] *= stretch[:,None]
    observed = np.broadcast_to(sites,(3,28,3)).copy()
    observed[:,:,2] *= stretch[:,None]
    observed = (observed+origin)*1000
    def xyz(points):
        return {k:v.tolist() for k,v in zip("xyz",points.T)}
    base = xyz(np.array([origin+[0,0,.21+(s-1)*.2] for s in stretch])*1000)
    for key in ("qx","qy","qz","qw"):
        base[key] = [float(key == "qw")]*3
    ref = {"FPS":30,"translation unit":"mm","base":base,
           "foam":{f"marker-{i+1:02d}":xyz(observed[:,27-i]) for i in range(28)}}
    ref_path = dataset / "data/deformable/foam stretching/json/soft/1.json"
    ref_digest = _write(ref_path,ref)
    payload = tmp_path/"soft-01.npz"
    np.savez(payload,rest=rest,tets=tets,xyz_m=frames,origin_m=origin,frame_s=np.arange(3)/30)
    receipt = tmp_path/"soft-01.json"
    _write(receipt,dict(schema="openbeam.gauge-stretch-replay/1",backend="synthetic affine test",
                        material="soft",trial=1,solver_warnings={},metadata_sha256=meta_digest,
                        reference_file_sha256=ref_digest,data_sha256=hashlib.sha256(payload.read_bytes()).hexdigest()))
    return receipt, dataset


def test_cli_scores_all_markers_and_unique_faces(recording,tmp_path):
    receipt, dataset = recording
    out = tmp_path/"report.json"
    assert cli.main(["score",str(receipt),"--profile","gauge-stretch","--benchmark-data",str(dataset),
                     "--out",str(out)]) == 0
    score = json.loads(out.read_bytes())
    assert score["public_reference_revision"] is None
    assert score["source_marker_for_nominal_site"][0] == "marker-28"
    assert score["markers"] == 28 and score["unique_marker_faces"] == 1 and score["published_marker_face_rows"] == 2
    assert score["maximum_fixture_error_mm"] < 1e-8
    assert max(score["model"].values()) < 1e-8
    assert max(score["affine_control"].values()) < 1e-8
    assert score["stationary_control"]["maximum_marker_displacement_error_mm"] == pytest.approx(17.5)
    assert score["stationary_control"]["rms_triangle_area_change_error_percentage_points"] == pytest.approx(
        np.sqrt((5**2+10**2)/3))


def test_agent_scores_the_same_fixture(recording,tmp_path):
    receipt, dataset = recording
    response = call_tool(AgentContext(root=tmp_path), "score", {
        "profile":"gauge-stretch", "run":receipt.name, "benchmark_data":dataset.name})
    assert response["ok"]
    assert response["score"] == score_run(receipt,profile="gauge-stretch",benchmark_data=dataset)


@pytest.mark.parametrize("problem",["bytes","clock","drive","fold","correspondence","warnings",
                                    "volume_overflow","marker_overflow","complex_frames"])
def test_rejects_unusable_evidence(recording,problem):
    receipt, dataset = recording
    info = json.loads(receipt.read_bytes())
    if problem == "bytes":
        info["reference_file_sha256"] = "0"*64
        error = "SHA-256"
    elif problem == "warnings":
        info["solver_warnings"] = {"BADQACC":1}
        error = "warning"
    elif problem in ("correspondence", "marker_overflow"):
        path = dataset / "data/deformable/foam stretching/json/soft/1.json"
        ref = json.loads(path.read_bytes())
        if problem == "correspondence":
            ref["foam"]["marker-01"]["x"][0] += 50
            error = "correspondence"
        else:
            ref["foam"]["marker-01"]["x"][-1] = 1e200
            error = "nonfinite marker"
        info["reference_file_sha256"] = _write(path,ref)
    else:
        payload = receipt.with_suffix(".npz")
        with np.load(payload) as z:
            arrays = dict(z)
        if problem == "clock":
            arrays["frame_s"] += .001
            error = "observed camera frame"
        elif problem == "fold":
            arrays["xyz_m"][-1,7,2] = -.1
            error = "folded"
        elif problem == "volume_overflow":
            # An interior element can overflow while the fixture and all 28 marker tracks stay finite.
            extra = np.array([[0,0,.1],[.001,0,.1],[0,.001,.1],[0,0,.101]])
            track = np.broadcast_to(extra, (3,4,3)).copy()
            track[-1] = extra[0] + (extra - extra[0]) * 1e120
            arrays["rest"] = np.vstack([arrays["rest"], extra])
            arrays["xyz_m"] = np.concatenate([arrays["xyz_m"], track], axis=1)
            arrays["tets"] = np.vstack([arrays["tets"], [8,9,10,11]])
            error = "nonfinite predicted tetrahedron"
        elif problem == "complex_frames":
            arrays["xyz_m"] = arrays["xyz_m"].astype(complex)
            error = "must be real"
        else:
            arrays["xyz_m"][-1,:,2] += .001
            error = "measured fixture"
        np.savez(payload,**arrays)
        info["data_sha256"] = hashlib.sha256(payload.read_bytes()).hexdigest()
    _write(receipt,info)
    with pytest.raises(ValueError,match=error):
        score_run(receipt,profile="gauge-stretch",benchmark_data=dataset)
