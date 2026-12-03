# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""The Python, CLI and MCP interfaces select the same evidence scorer."""

import json
from pathlib import Path

import pytest

from openbeam_v2e import cli
from openbeam_v2e.agents import steps
from openbeam_v2e.agents.mcp_server import McpServer
from openbeam_v2e.agents.tools import AgentContext, call_tool
from openbeam_v2e.score import ScoreOptions, score_run


def test_tissue_mcp_and_python_write_returned_report(tmp_path, monkeypatch):
    from openbeam_v2e.score import tissue_actions

    bundle = tmp_path / "runs" / "physical-actions"
    bundle.mkdir(parents=True)
    expected = {"schema": "v2e.tissue-action-score/1", "passed": False, "cases": {"lift": {"status": "unmeasured"}}}

    def score(run):
        assert run == bundle
        return expected

    monkeypatch.setattr(tissue_actions, "score_tissue_actions", score)
    assert score_run(bundle, profile="tissue-actions") == expected
    server = McpServer(AgentContext(root=tmp_path))
    result = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "score", "arguments": {
        "run": "runs/physical-actions", "profile": "tissue-actions", "out": "scores"}}})["result"]
    assert result["isError"] is False
    assert result["structuredContent"]["score"] == expected
    assert result["structuredContent"]["run"] == "runs/physical-actions"
    assert json.loads((tmp_path / "scores/score.json").read_text()) == expected


def test_robosimready_cli_forwards_case_and_all_evidence(tmp_path, monkeypatch, capsys):
    from openbeam_v2e.score import robosimready

    monkeypatch.chdir(tmp_path)
    for name in ("upstream", "data"):
        (tmp_path / name).mkdir()
    for name in ("sponge.zip", "objects.json", "grasp.json"):
        (tmp_path / name).touch()
    expected = {"case_id": "input_3d_001", "benchmark_checkout": tmp_path / "upstream",
                "benchmark_data": tmp_path / "data", "objects": tmp_path / "objects.json",
                "grasp_report": tmp_path / "grasp.json"}
    report = {"case": "input_3d_001", "geometry": "unmeasured"}

    def score(run, **kwargs):
        assert run == tmp_path / "sponge.zip" and kwargs == expected
        return report

    monkeypatch.setattr(robosimready, "score_robosimready", score)
    assert cli.main(["score", "sponge.zip", "--profile", "robosimready", "--case-id", "input_3d_001",
                     "--benchmark-checkout", "upstream", "--benchmark-data", "data", "--objects", "objects.json",
                     "--grasp-report", "grasp.json", "--out", "scores/sponge.json"]) == 0
    assert json.loads(capsys.readouterr().out)["score"] == json.loads(Path("scores/sponge.json").read_text()) == report


@pytest.mark.parametrize("profile,extra,error", [
    ("worlds", {"objects": "manifest"}, "robosimready"),
    ("tissue-actions", {"case_id": "one"}, "robosimready"),
    ("tissue-actions", {"reference": "world"}, "worlds"),
    ("tissue-actions", {"options": ScoreOptions(attitude_floor_deg=5)}, "worlds"),
    ("robosimready", {"scene": "scene.json"}, "worlds"),
    ("robosimready", {"case_id": "one"}, "benchmark_checkout"),
    ("robosimready", {"case_id": " ", "benchmark_checkout": "upstream"}, "case_id"),
    ("robosimready", {"case_id": "one", "benchmark_checkout": "upstream"}, "ZIP"),
    ("other", {}, "unknown score profile"),
])
def test_score_api_refuses_incompatible_profile_arguments(tmp_path, profile, extra, error):
    with pytest.raises(ValueError, match=error):
        score_run(tmp_path, profile=profile, **extra)


@pytest.mark.parametrize("key", ["run", "benchmark_checkout", "benchmark_data", "objects", "grasp_report", "out"])
def test_benchmark_paths_cannot_escape_agent_context(tmp_path, key):
    (tmp_path / "submission.zip").touch()
    args = {"profile": "robosimready", "run": "submission.zip", "case_id": "input_3d_001", "benchmark_checkout": "."}
    args[key] = "../elsewhere"
    result = call_tool(AgentContext(root=tmp_path), "score", args)
    assert result["error"]["code"] == "bad_arguments" and "outside the workspace" in result["error"]["message"]


def test_profile_never_falls_back_to_an_older_world_scorer(tmp_path, monkeypatch):
    def legacy(run, out=None):
        pytest.fail("an older worlds-only implementation must not receive tissue evidence")

    monkeypatch.setattr(steps, "resolve", lambda name: legacy)
    result = call_tool(AgentContext(root=tmp_path), "score", {"profile": "tissue-actions", "run": "."})
    assert result["error"]["code"] == "step_unavailable"
