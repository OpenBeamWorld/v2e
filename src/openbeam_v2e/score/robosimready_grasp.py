# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Measured Panda pickup and release evidence from RoboSimReady object reports."""
from __future__ import annotations

from collections import Counter
import math


GRASP_TASK = "object_3d_free_grasp_lift_release"
UNITS = {
    "grasp_acquired": "bool",
    "bilateral_hold_fraction": "fraction",
    "relative_grasp_drift_m": "m",
    "target_transport_m": "m",
    "target_lift_m": "m",
    "final_gap_m": "m",
    "sustained_separation_s": "s",
    "final_residual_force_N": "N",
}


def _measurement(name, value):
    if value is None:
        return None
    if name == "grasp_acquired":
        valid = type(value) is bool
    else:
        valid = type(value) in (float, int) and math.isfinite(value)
        if valid and name == "bilateral_hold_fraction":
            valid = 0 <= value <= 1
    if not valid:
        raise ValueError(f"invalid Panda grasp measurement {name}")
    return value


def _control(name, control):
    raw = control.get("measurements") or {}
    score = control.get("score") or {}
    if score.get("control", name) != name:
        raise ValueError(f"mismatched Panda grasp control {name}")
    values = {key: _measurement(key, raw[key]) for key in UNITS if key in raw}
    failed = {}
    seen = set()
    for metric in score.get("metrics", []):
        key = metric["measurement"]
        if key in seen:
            raise ValueError(f"duplicate Panda grasp metric {key}")
        seen.add(key)
        if metric.get("required") is True and metric["status"] == "fail":
            failed[key] = metric["stage"]
        if key in UNITS:
            if metric["unit"] != UNITS[key]:
                raise ValueError(f"incorrect units for Panda grasp metric {key}")
            observed = _measurement(key, metric.get("value"))
            if key in values and values[key] != observed:
                raise ValueError(f"raw and scored Panda grasp measurements differ for {key}")
            values[key] = observed
    return {"score_status": score.get("status"), "measurements": values, "failed_required_metrics": failed}


def object_grasp(report):
    """Keep normal and negative controls distinct, including reported reasons when no trajectory was measured."""
    for task in report.get("dynamic", {}).get("tasks", {}).get("results", []):
        if (task.get("task_id"), task.get("profile"), task.get("kind")) != (GRASP_TASK, "panda", "grasp_lift_release"):
            continue
        controls = task.get("controls") or {}
        return {"status": task["status"], "reason": task.get("reason"),
                "controls": {name: _control(name, controls[name]) for name in ("normal", "no_contact", "no_close")
                             if controls.get(name) is not None}}
    return None


def grasp_summary(trials):
    """Count each failed phase once per trial with measured normal-action evidence."""
    measured = [trial["controls"]["normal"] for trial in trials
                if any(value is not None for value in trial["controls"].get("normal", {}).get("measurements", {}).values())]
    acquired = [c["measurements"]["grasp_acquired"] for c in measured if c["measurements"].get("grasp_acquired") is not None]
    phases = Counter(stage for c in measured for stage in set(c["failed_required_metrics"].values()))
    return {"reported_tasks": len(trials), "task_status_counts": dict(Counter(t["status"] for t in trials)),
            "with_normal_measurements": len(measured), "acquisition_measured": len(acquired),
            "acquired": sum(acquired), "normal_failed_stage_counts": dict(sorted(phases.items()))}
