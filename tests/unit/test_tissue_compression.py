# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Source-bound compression scoring and normal CLI/MCP dispatch."""
import hashlib
import json
import math
from statistics import mean, median
from zipfile import ZipFile

import pytest

from openbeam_v2e import cli
from openbeam_v2e.agents.mcp_server import McpServer
from openbeam_v2e.agents.tools import AgentContext
from openbeam_v2e.score import score_run
from openbeam_v2e.score import tissue_compression as comp


@pytest.fixture
def measurements(tmp_path, monkeypatch):
    archive, receipt = tmp_path/"rheometer.zip", tmp_path/"prediction.json"
    cases = {}
    with ZipFile(archive, "w") as z:
        for d, count in enumerate(comp.DONOR_COUNTS, 1):
            for i in range(1, count+1):
                name = f"PSC{d:02}{i:02}"
                folder = f"Rheometer data/Spinal cord {d}/PSC{d:02}_RHE/{name}"
                radius, height = .004+i*.0001, .005
                area = math.pi*radius**2
                # Each test donor has a distinct stiffness, absent from the donor-1 controls.
                e = 1000 if d == 1 else 1000*d
                rows = ["time,displacement,force"]
                for tick in range(100):
                    s = tick/600
                    rows.append(f"{tick},{.00017-s*height},{.002-e*area*s}")
                z.writestr(folder+"/mean_neg.csv","\n".join(rows))
                z.writestr(folder+"/geometry.yaml",f"type: Cylinder\ngrid_scale: 1\nheight: {height}\nradius: {radius}\n")
                cases[name] = {"predicted_force_n":[e*area*s+(0 if d == 1 else (d+i)/1000) for s in comp.STRAINS]}
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(comp,"ARCHIVE_SHA256",digest)
    info = {"schema":"openbeam.tissue-compression/1","backend":"fixture","calibration_donor":1,
            "strains":list(comp.STRAINS),"cases":cases}
    receipt.write_text(json.dumps(info))
    return receipt, archive, info


def test_tared_force_geometry_controls_and_unequal_donor_weights(measurements):
    receipt, archive, _ = measurements
    score = score_run(receipt,profile="tissue-compression",benchmark_data=archive)
    assert score["calibration"]["linear_modulus_pa"] == pytest.approx(1000)
    assert score["calibration"]["median_stress_pa"] == pytest.approx([1000*s for s in comp.STRAINS])
    assert sum(r["role"]=="held_out" for r in score["cases"].values()) == 49
    expected = {str(d):median(d+i for i in range(1,n+1)) for d,n in enumerate(comp.DONOR_COUNTS,1) if d>1}
    measured = score["held_out"]["submitted"]
    assert measured["donor_median_rmse_mn"] == pytest.approx(expected)
    assert measured["mean_donor_median_rmse_mn"] == pytest.approx(mean(expected.values()))
    assert measured["median_donor_median_rmse_mn"] == pytest.approx(median(expected.values()))
    assert measured["mean_peak_strain_bias_mn"] == pytest.approx(
        mean(d+i for d,n in enumerate(comp.DONOR_COUNTS,1) if d>1 for i in range(1,n+1)))
    row = score["cases"]["PSC0201"]
    assert row["observed_force_n"] == pytest.approx([2000*math.pi*.0041**2*s for s in comp.STRAINS])
    assert row["linear"]["force_n"] == pytest.approx([f/2 for f in row["observed_force_n"]])
    assert row["empirical"]["force_n"] == pytest.approx(row["linear"]["force_n"])
    assert sum(score["paired_specimen_rmse"]["submitted_vs_linear"].values()) == 49


def test_explicit_failure_retains_denominator_and_controls(measurements):
    receipt, archive, info = measurements
    info["cases"]["PSC0201"] = {"status":"failed","reason":"solver convergence"}
    receipt.write_text(json.dumps(info))
    score = comp.score_tissue_compression(receipt,archive)
    assert score["cases"]["PSC0201"]["failure_reason"] == "solver convergence"
    assert score["held_out"]["submitted"]["scored"] == 48
    assert score["held_out"]["submitted"]["mean_donor_median_rmse_mn"] is None
    assert score["held_out"]["submitted"]["donor_median_rmse_mn"]["2"] is None
    assert score["held_out"]["linear"]["scored"] == 49
    assert score["paired_specimen_rmse"]["submitted_vs_empirical"]["unmeasured"] == 1


@pytest.mark.parametrize("bad",["foreign_archive","corrupt_crc","unknown_archive_claim","missing_train","missing_test",
                                "bad_grid","boolean","wrong_count","failure_and_values","other_donor"])
def test_fail_closed(measurements, monkeypatch, bad):
    receipt, archive, info = measurements
    if bad == "foreign_archive":
        archive.write_bytes(archive.read_bytes()+b"x")
    elif bad == "corrupt_crc":
        data = bytearray(archive.read_bytes())
        data[data.index(b"time,displacement,force")] ^= 1
        archive.write_bytes(data)
        monkeypatch.setattr(comp,"ARCHIVE_SHA256",hashlib.sha256(data).hexdigest())
    elif bad == "unknown_archive_claim":
        info["archive_sha256"] = "0"*64
    elif bad == "missing_train":
        del info["cases"]["PSC0101"]
    elif bad == "missing_test":
        del info["cases"]["PSC0201"]
    elif bad == "bad_grid":
        info["strains"][2] = .031
    elif bad == "boolean":
        info["cases"]["PSC0201"]["predicted_force_n"][1] = True
    elif bad == "wrong_count":
        info["cases"]["PSC0201"]["predicted_force_n"].pop()
    elif bad == "failure_and_values":
        info["cases"]["PSC0201"].update(status="failed",reason="unmeasured")
    else:
        info["calibration_donor"] = 2
    receipt.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        comp.score_tissue_compression(receipt, archive)


def test_invalid_reference_ticks_and_negative_instrument_noise():
    rows = ["time,displacement,force"] + [f"{i},{-.0017*i/99},{.5 if i==3 else -i*.002}" for i in range(100)]
    curve = "\n".join(rows).encode()
    assert len(comp._measured_curve(curve,.01)) == 14
    for payload,height in ((curve,.1), (curve.replace(b"3,-",b"2,-",1),.01),
                           (b"\n".join(curve.splitlines()[:-1]),.01), (curve.replace(b"0.5",b"nan",1),.01)):
        with pytest.raises(ValueError):
            comp._measured_curve(payload,height)


def test_cli_and_confined_agent_write_the_same_report(measurements, tmp_path, capsys):
    receipt, archive, _ = measurements
    want=score_run(receipt,profile="tissue-compression",benchmark_data=archive)
    out=tmp_path/"score.json"
    assert cli.main(["score",str(receipt),"--profile","tissue-compression","--benchmark-data",str(archive),"--out",str(out)]) == 0
    assert json.loads(out.read_bytes()) == want
    server=McpServer(AgentContext(root=tmp_path))
    args={"run":receipt.name,"profile":"tissue-compression","benchmark_data":archive.name}
    def call(options):
        return server.handle({"jsonrpc":"2.0","id":1,"method":"tools/call",
                              "params":{"name":"score","arguments":options}})["result"]
    assert call(args)["structuredContent"]["score"] == want
    assert call({**args,"benchmark_data":"../outside.zip"})["isError"]
    with pytest.raises(ValueError,match="benchmark_data"):
        score_run(receipt,profile="tissue-compression")
    with pytest.raises(ValueError,match="only benchmark_data"):
        score_run(receipt,profile="tissue-compression",benchmark_data=archive,case_id="PSC0201")
