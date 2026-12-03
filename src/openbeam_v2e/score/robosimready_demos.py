# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Public DROID appearance and replay subscore from independently bound native reports."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from openbeam_v2e.schema import jsonio


COMPONENTS = ("held_out_wrist", "given_scene", "moved_region", "target_region")
MEASURES = (*COMPONENTS, "interaction")
# Canonical {repository-relative Python source path: SHA-256 of its Git bytes}, 103 files at 7f2aa14.
PUBLIC_DEMO_SOURCE_SHA256 = "2b5cca58e0886122c925b869f413a74068f6e8429b6d969ed48dc89305e644d4"


def _submission_inventory(directory):
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(directory):
            raise ValueError("demo submission contains a symbolic link or escaping path")
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                files[path.relative_to(directory).as_posix()] = digest.hexdigest()
        elif not path.is_dir():
            raise ValueError("demo submission contains a non-regular file")
    return files


def _evidence(report, report_path, report_sha256):
    parent = Path(report_path).parent.resolve()
    receipt = parent / "demo-evidence.json"
    evidence = {"source_bound": False, "status": "missing_receipt"}
    if receipt.is_symlink() or not receipt.resolve().is_relative_to(parent):
        raise ValueError("demo evidence receipt escapes the report directory")
    if not receipt.is_file():
        return evidence
    raw = receipt.read_bytes()
    entry = jsonio.loads(raw.decode("utf-8"))
    evidence["receipt_sha256"] = hashlib.sha256(raw).hexdigest()
    if not isinstance(entry, dict) or entry.get("schema") != "v2e.robosimready-demo-evidence/1":
        raise ValueError("invalid demo evidence receipt")
    cohort = entry.get("cohort")
    if not isinstance(cohort, str) or not cohort.strip():
        raise ValueError("demo evidence needs a cohort identifier")
    evidence["cohort"] = cohort
    expected = {k: report[k] for k in ("episode", "engine", "protocol_sha256")}
    expected.update(report_sha256=report_sha256, evaluator_source_sha256=PUBLIC_DEMO_SOURCE_SHA256)
    for key, value in expected.items():
        if entry.get(key) != value:
            evidence["status"] = "mismatched_" + key
            return evidence
    directory = parent / "submission"
    if directory.is_symlink() or not directory.resolve().is_relative_to(parent):
        raise ValueError("demo submission escapes the report directory")
    if not directory.is_dir():
        evidence["status"] = "missing_submission_directory"
        return evidence
    files = _submission_inventory(directory)
    digest = jsonio.canonical_sha256(files)
    evidence.update(submission_map_sha256=digest, submission_files=len(files),
                    evaluator_source_sha256=PUBLIC_DEMO_SOURCE_SHA256)
    if entry.get("submission_map_sha256") != digest:
        evidence["status"] = "mismatched_submission"
        return evidence
    scene = "scene.xml" if report["engine"] == "mujoco" else "scene.usda"
    if report["status"] == "no_scene":
        supported = scene not in files and report.get("error") == f"no {scene}"
    elif report["status"] == "rejected":
        reasons = report.get("rejected")
        supported = (scene in files and isinstance(reasons, list) and bool(reasons)
                     and all(isinstance(r, str) and r.strip() for r in reasons)
                     and ("no objects.json" not in reasons or "objects.json" not in files))
    elif report["status"] == "unloadable":
        supported = scene in files and isinstance(report.get("error"), str) and bool(report["error"].strip())
    else:
        supported = scene in files and "objects.json" in files
    evidence.update(source_bound=supported, status="verified" if supported else "unconfirmed_submission_outcome",
                    entrypoint_sha256=files.get(scene))
    return evidence


def _ssim(block):
    """Return an explicit empty regional observation as zero. An absent metric stays unknown."""
    if not isinstance(block, dict) or "frames" not in block or "ssim" not in block:
        return None
    frames, value = block["frames"], block["ssim"]
    if type(frames) is not int or frames < 0:
        raise ValueError("invalid demo frame count")
    if value is None:
        return frames, None
    if (frames == 0 or type(value) not in (int, float) or not math.isfinite(value) or not -1 <= value <= 1):
        raise ValueError("invalid frame-supported demo SSIM")
    return frames, float(value)


def _appearance(static):
    wrist = static.get("held_out", {})
    given = static.get("given_views", {})
    scores = dict.fromkeys(COMPONENTS)
    explicit_missing = []
    if wrist.get("view") == "wrist":
        item = _ssim(wrist)
        if item is not None:
            scores["held_out_wrist"] = 0. if item[1] is None else item[1]
            if item[1] is None:
                explicit_missing.append("held_out_wrist")
    if given.get("views") != ["ext1", "ext2"]:
        return scores, explicit_missing
    by_view = given.get("by_view", {})
    for key, metric in (("scene", "given_scene"), ("moved", "moved_region"), ("target", "target_region")):
        summary = given.get("scene") if key == "scene" else given.get("object", {}).get(key)
        measured = _ssim(summary)
        pieces = [_ssim(by_view.get(camera, {}).get(key)) for camera in ("ext1", "ext2")]
        if measured is None or None in pieces:
            continue
        count = sum(n for n, value in pieces)
        present = [(n, val) for n, val in pieces if val is not None]
        weight = sum(n for n, val in present)
        value = math.fsum(n * val for n, val in present) / weight if weight else None
        agrees = (measured[1] is None and value is None) or (
            measured[1] is not None and value is not None and math.isclose(measured[1], value, rel_tol=1e-12, abs_tol=1e-12))
        if measured[0] != count or not agrees:
            raise ValueError(f"demo {key} disagrees with frame-weighted exterior views")
        scores[metric] = 0. if value is None else measured[1]
        if value is None:
            explicit_missing.append(metric)
    return scores, explicit_missing


def public_demo_item(report, row, *, report_path, report_sha256):
    """Bind one current-protocol demo report to an execution receipt and the actual submission bytes."""
    evidence = _evidence(report, report_path, report_sha256)
    values = dict.fromkeys(MEASURES)
    if evidence["source_bound"] and not row["evaluator_error"]:
        if row["reconstruction_failure"]:
            values = dict.fromkeys(MEASURES, 0.)
        else:
            scores, empty = _appearance(report.get("static", {}))
            values.update(scores, interaction=float(row["measurements"]["replay_passed"]))
            evidence["zero_credit_missing_ssim"] = empty
    return {"public_demo_evidence": evidence, "public_demo_measures": values}


def public_demo_score(rows, protocols):
    """Aggregate per episode before combining equally weighted appearance components and binary replay."""
    cohorts = {r["public_demo_evidence"]["cohort"] for r in rows.values() if r["public_demo_evidence"]["source_bound"]}
    if len(cohorts) > 1:
        raise ValueError("demo evidence combines distinct source-bound cohorts")
    count = len(protocols)
    components = {}
    for name in MEASURES:
        values = {i: row["public_demo_measures"][name] for i, row in rows.items()}
        missing = [i for i in protocols if values.get(i) is None]
        points = math.fsum(v for v in values.values() if v is not None)
        components[name] = {"eligible_items": count, "verified_items": count - len(missing), "unverified_ids": missing,
                            "confirmed_points": points, "score_0_100": 100 * points / count if count and not missing else None}
    scores = [components[k]["score_0_100"] for k in COMPONENTS]
    appearance = math.fsum(scores) / len(scores) if None not in scores else None
    interaction = components["interaction"]["score_0_100"]
    complete = appearance is not None and interaction is not None
    return {"complete": complete, "cohort": next(iter(cohorts), None), "components": components,
            "appearance_0_100": appearance, "interaction_0_100": interaction,
            "demo_track_score_0_100": (appearance + interaction) / 2 if complete else None,
            "required_evaluator_source_sha256": PUBLIC_DEMO_SOURCE_SHA256}
