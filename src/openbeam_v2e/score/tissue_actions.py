# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Offline scoring of OpenBeam's native tissue action evidence bundle."""
from __future__ import annotations

from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

import numpy as np
from openbeam_v2e.schema import jsonio

from .native_material import read_material
from .native_volume import read_volume_witness


TAIL_SAMPLES = 10
TISSUE_GRIP_TARGET = .45
MIN_COMPRESSION = 0.10
MIN_RECOVERY = 0.90
PICKUP_TRAVEL_M = 0.05  # Native SO-101 testlift displacement.
MIN_PICKUP_FRACTION = 0.80
MAX_VOLUME_CHANGE = 0.10
MAX_INVERTED = 0.01


def unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate JSON field: {key}")
        data[key] = value
    return data


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def member(archive, name):
    entries = [info for info in archive.infolist() if info.filename == name]
    if len(entries) != 1 or not 0 < entries[0].file_size <= 32_000_000:
        raise ValueError(f"invalid archive member: {name}")
    return json.loads(archive.read(entries[0]), object_pairs_hook=unique)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def bounded(run, *parts):
    path = run.joinpath(*parts).resolve()
    check(path.is_relative_to(run), "evidence path escapes run directory")
    return path


def number(v):
    check(type(v) in (float, int) and math.isfinite(v), "invalid native scalar")
    return v


def count(v):
    check(type(v) is int and v >= 0, "invalid native counter")
    return v


def expected_counts(asset):
    authored = asset["counts"]
    helper = int(authored["authored_nodes"] >= 9)
    return authored["authored_nodes"] + helper, authored["beams"] + 8 * helper


def drop_result(raw, asset):
    """Validate every snapshot before using it to infer a physical rejection."""
    nodes, beams = expected_counts(asset)
    protocol = {"schema": "openbeam.object-contact/1", "step_s": .0005, "sample_interval_steps": 100,
                "drop_m": .15, "body": asset["body"], "expected_nodes": nodes, "expected_beams": beams,
                "free_nodes": len(asset["nodes"])}
    check(all(raw.get(k) == v for k, v in protocol.items()), "drop protocol or topology differs from package")
    rows = raw["samples"]
    check(len(rows) == 61 and count(raw["actor_id"]) > 0, "incomplete native drop")
    for i, r in enumerate(rows):
        check(r["valid"] is True and count(r["actor_id"]) == raw["actor_id"]
              and count(r["nodes"]) == nodes and count(r["beams"]) == beams, "drop actor changed")
        check(count(r["physics_steps"]) == rows[0]["physics_steps"] + i * 100, "discontinuous drop clock")
        check(count(r["ground_contact_nodes"]) <= len(asset["nodes"]), "invalid ground-contact count")
        count(r["reset_count"])
        check(count(r["broken_beams"]) <= beams
              and (i == 0 or r["reset_count"] or r["broken_beams"] >= rows[i - 1]["broken_beams"]),
              "invalid cumulative break count")
        number(r["bottom_clearance_m"])
        for key in ("max_speed_mps", "max_abs_beam_stress_n", "ground_contact_force_n"):
            check(number(r[key]) >= 0, f"negative {key}")
    first, last = rows[0], rows[-1]
    check(abs(first["bottom_clearance_m"] - .15) <= .03 and first["ground_contact_nodes"] == 0
          and first["max_speed_mps"] <= .3, "unverified drop release")
    tail = rows[-TAIL_SAMPLES:]
    reasons = []
    if any(r["reset_count"] for r in rows):
        reasons.append("native_actor_reset")
    elif last["broken_beams"]:
        reasons.append("broken_beams")
    elif min(r["bottom_clearance_m"] for r in tail) < -.03:
        reasons.append("penetrated_ground")
    else:
        check(any(r["ground_contact_nodes"] and r["ground_contact_force_n"] > 0 for r in tail),
              "physical ground contact unavailable")
        if any(r["max_speed_mps"] > .05 or abs(r["bottom_clearance_m"]) > .03 for r in tail):
            reasons.append("unsettled")
    status = "failed" if reasons else "passed"
    metrics = {"final_broken_beams": last["broken_beams"], "sample_count": len(rows),
               "peak_ground_contact_force_n": max(r["ground_contact_force_n"] for r in rows),
               "peak_abs_beam_stress_n": max(r["max_abs_beam_stress_n"] for r in rows),
               "tail_max_speed_mps": max(r["max_speed_mps"] for r in tail),
               "first_observed_break_step": next((r["physics_steps"] for r in rows if r["broken_beams"]), None)}
    return {"status": status, "stable": status, "native": {"contact_reasons": reasons, "drop_measurements": metrics,
            "gates": {"native_load": "passed", "drop_and_settle": status, "stability": status}}}


def score_native_drop(package: Path, contact_report: Path, objects: Path | None = None) -> dict:
    """Score a standalone 150 mm free drop against the exact actor ZIP used in the trial."""
    asset = read_material(package, objects, for_native_run=True)
    evidence = contact_report.read_bytes()
    raw = jsonio.loads(evidence.decode("utf-8"))
    check(isinstance(raw, dict) and raw.get("package_sha256") == asset["package_sha256"],
          "native drop package digest mismatch")
    check(raw.get("loaded") is True, "native drop load was not confirmed")
    try:
        result = drop_result(raw, asset)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("incomplete native drop evidence") from exc
    return {"schema": "v2e.native-drop/1", "body": asset["body"], "package_sha256": asset["package_sha256"],
            "contact_report_sha256": hashlib.sha256(evidence).hexdigest(), **result}


def contact_channels(contact, names, pad_groups, ids):
    check((contact["object_actor"], contact["arm_actor"]) == ids, "solver contact actor changed")
    def forces(points, expected, partner):
        check(set(points) == expected, "solver contact node identity changed")
        touched = {}
        for n, (flag, other, x, y, z) in points.items():
            check(type(flag) is int and flag in (0, 1) and type(other) is int, "invalid contact identity")
            f = tuple(map(number, (x, y, z)))
            check(flag or not any(f), "nonzero force without solver contact")
            if flag and other == partner:
                touched[n] = f
        return touched
    on_arm = forces(contact["nodes"], names, ids[1])
    pads = forces(contact["pads"], pad_groups[0] | pad_groups[1], ids[0])
    sides = [group.intersection(pads) for group in pad_groups]
    magnitudes = [math.hypot(*(sum(pads[n][i] for n in sorted(side)) for i in range(3))) for side in sides]
    return all(sides), magnitudes, not on_arm and not pads


def points(positions, expected):
    check(set(positions) == expected, "sampled node identities differ from declared topology")
    for p in positions.values():
        check(len(p) == 3 and all(type(v) in (float, int) and math.isfinite(v) for v in p),
              "invalid measured node position")


def fracture_history(raw, asset):
    """Identify measured transitions using the native index map from the settled actor."""
    initial = raw["initial_object"]
    named = "tissue_beam_state" in initial
    source = {tuple(sorted(edge)) for edge in asset["beams"]}
    beam_count = expected_counts(asset)[1]
    identities, broken, events = {}, set(), []
    previous = (0, 0)
    initial_step = count(raw["initial_clock"]["physics_steps"])
    samples = (("settle", initial_step, initial),)
    trace = ((r["phase"], r["state"]["physics_steps"], r["body"]) for r in raw["samples"])
    for i, (phase, step, body) in enumerate(itertools.chain(samples, trace)):
        check(count(step) == initial_step + i * 100, "discontinuous fracture observation clock")
        counts = (count(body["broken_beams"]), count(body["arm_broken_beams"]))
        check(counts[0] <= beam_count and all(now >= old for now, old in zip(counts, previous)),
              "native break counters regressed or exceeded actor bounds")
        check(("tissue_beam_state" in body) == named, "named fracture telemetry availability changed")
        newly_broken = None
        if named:
            observed, current = {}, set()
            for index, a, b, flag in body["tissue_beam_state"]:
                check(count(index) < beam_count and index not in observed and isinstance(a, str)
                      and isinstance(b, str) and type(flag) is bool, "invalid native beam state")
                observed[index] = tuple(sorted((a, b)))
                if flag:
                    current.add(index)
            if i == 0:
                check(len(observed) == len(asset["beams"]) and set(observed.values()) == source,
                      "settled beam identities differ from submitted topology")
                identities = observed
            else:
                check(all(identities.get(index) == pair for index, pair in observed.items()),
                      "native beam index changed endpoints")
            new = current - broken
            check(broken <= current and len(new) <= counts[0] - previous[0],
                  "named fractures disagree with the actor break count")
            newly_broken = [{"native_index": index, "nodes": list(identities[index])} for index in sorted(new)]
            broken = current
        if counts != previous:
            events.append({"phase": phase, "physics_step": step, "object_total": counts[0], "arm_total": counts[1],
                           "new_tissue_beams": newly_broken})
        previous = counts
    return {"named_tissue_breaks_available": named, "breakage_events": events,
            "first_observed_break": events[0] if events else None}


def grasp_result(raw, case, asset, archive, *, readiness_grip=None):
    pickup = case["action"] == "pickup"
    wanted = {"schema": "openbeam.so101-native-grasp/1", "physics_step_s": .0005, "control_hz": 20,
              "grip_target_rad": TISSUE_GRIP_TARGET if readiness_grip is None else readiness_grip,
              "close_seconds": 3., "grip_lead_rad": .02,
              "tip_height_m": .009, "probe_clearance_m": None, "prompt_switches": False,
              "object": asset["body"] + ".jbeam",
              "tissue_action": "squeeze_lift_release" if pickup else "supported_squeeze_release"}
    check(all(k in raw and raw[k] == v for k, v in wanted.items()), "wrong native action or trajectory")
    phases = [("hover", 60), ("descend", 60), ("close", 60), ("hold", 20)]
    if pickup:
        phases.extend([("testlift", 40), ("lift_hold", 20), ("lower", 40)])
    phases.extend([("release", 40), ("retreat", 40)])
    samples = raw["samples"]
    check([r["phase"] for r in samples] == [p for p, n in phases for _ in range(n)], "incomplete action schedule")
    with ZipFile(archive) as z:
        material = member(z, "vehicles/so101_foam/tissue_material.json")
        shape = material["shape_xyz"]
        if "rest_nodes_m" in material:
            check(raw.get("source_nodes_m") == asset["nodes"], "recorded rest nodes differ from the material package")
            points(raw["source_nodes_m"], set(asset["nodes"]))
        arm = member(z, "vehicles/so101/so101.jbeam")["so101"]
    tris = [tri for tri in arm["triangles"][1:] if isinstance(tri, list)]
    pads = [{n for t in tris if len(t) == 3 and all(n.startswith(prefix) for n in t) for n in t}
            for prefix in ("gc", "mc")]
    check(all(pads), "native archive lacks gripper contact patches")
    nodes, beam_count = expected_counts(asset)
    names = set(asset["nodes"])
    links = {tuple(sorted((a,b))): math.dist(asset["nodes"][a], asset["nodes"][b]) for a,b in asset["beams"]}
    initial = raw["initial_object"]
    ids = (count(initial["contact"]["object_actor"]), count(raw["robot"]))
    check(min(ids) > 0 and ids[0] != ids[1], "invalid native actors")
    initial_clock = raw["initial_clock"]
    prev_time = number(initial_clock["sim_time"])
    labels, strains = [], []
    previous = (0, 0)
    peak_force, peak_stress = 0., 0.
    for i, body in enumerate(itertools.chain([initial], (r["body"] for r in samples))):
        state = initial_clock if i == 0 else samples[i-1]["state"]
        check(count(state["physics_steps"]) == count(initial_clock["physics_steps"]) + 100*i
              and count(state["physics_step"]) == count(initial_clock["physics_step"]) + 100*i
              and math.isclose(number(state["physics_time"]), state["physics_step"]*.0005, abs_tol=1e-7)
              and math.isclose(number(state["sim_time"]), number(body["sim_time"]), abs_tol=1e-7)
              and (i == 0 or abs(state["sim_time"] - prev_time - .05) <= 1e-5),
              "discontinuous native observation clock")
        prev_time = state["sim_time"]
        if i:
            check(state["sim_mode"] == "stepped" and state["robot"]["instance_id"] == ids[1],
                  "native control actor changed")
        check(count(body["node_count"]) == nodes and count(body["beam_count"]) == beam_count, "native topology mismatch")
        breaks = (count(body["broken_beams"]), count(body["arm_broken_beams"]))
        check(breaks[0] <= beam_count and all(a >= b for a,b in zip(breaks, previous))
              and (not i or breaks[1] == state["broken_beams"]), "native break counts disagree")
        previous = breaks
        points(body["nodes"], names)
        points(body["pads"], pads[0] | pads[1])
        bilateral, forces, free = contact_channels(body["contact"], names, pads, ids)
        peak_force = max(peak_force, sum(forces))
        stress = body["beam_stress"]["beams"]
        check(len(stress) == len(links) and {tuple(sorted((a,b))) for a,b,_,_ in stress} == set(links),
              "beam force topology mismatch")
        check(all(number(limit) >= 0 for _,_,_,limit in stress), "invalid beam strength")
        peak_stress = max(peak_stress, max(abs(number(f)) for _,_,f,_ in stress))
        strains.append([math.dist(body["nodes"][a], body["nodes"][b]) / rest - 1 for (a,b),rest in links.items()])
        centre = np.mean(list(body["nodes"].values()), axis=0)
        tcp = np.mean(list(body["pads"].values()), axis=0)
        labels.append({"centre": centre, "tcp": tcp, "bottom": min(p[2] for p in body["nodes"].values()),
                       "solver_two_pad": bilateral, "solver_pad_force_n": dict(zip(("fixed", "moving"), forces)),
                       "released": free, "strain": max(map(abs, strains[-1]))})
    # Derive every label from positions and contact vectors. Saved teacher and benchmark verdicts are unused.
    trace = [{"phase": r["phase"], "body": r["body"], "label": label} for r, label in zip(samples, labels[1:])]
    loaded = [r["label"] for r in trace if r["phase"] in ("close", "hold") and r["label"]["solver_two_pad"]
              and min(r["label"]["solver_pad_force_n"].values()) > 0]
    peak_strain = max(r["strain"] for r in labels)
    span = float(np.ptp(strains[-TAIL_SAMPLES:], axis=0).max())
    reasons, stability = [], []
    if any(previous):
        stability.append("broken_beams")
    if peak_strain > .6:
        stability.append("large_strain")
    released = all(r["released"] for r in labels[-TAIL_SAMPLES:])
    if not released:
        reasons.append("release_failed")
    elif span > .02:
        stability.append("post_release_motion")
    deformation = max((r["strain"] - labels[0]["strain"] for r in loaded), default=None)
    intact = not any(previous) and peak_strain <= .6
    if deformation is None or deformation < .02 or (readiness_grip is not None and not intact):
        reasons.append("squeeze_failed")
    volumes, orientation = grasp_volumes(shape, asset["nodes"], initial, samples)
    if readiness_grip is None and any(abs(v["volume_change_fraction"]) > MAX_VOLUME_CHANGE or v["inverted_fraction"] > MAX_INVERTED
           or v["collapsed_tetrahedra"] for v in volumes.values()):
        stability.append("volume_integrity")
    report = {"samples": trace, "initial_object": initial}
    item = {"volumes": volumes, "trajectory_orientation": orientation}
    if not pickup and raw.get("squeeze_clearance") is not None:
        item["approach_clearance"] = approach_clearance(initial, samples, labels, pads)
    if pickup:
        ref = [r["label"] for r in trace if r["phase"] == "hold"][-1]
        hold = [r["label"] for r in trace if r["phase"] == "lift_hold"]
        # Eleven 20 Hz samples span a full half second.
        for row in hold:
            row["object_rise_m"] = float(row["centre"][2] - ref["centre"][2])
        motion = pickup_response(report)
        item["pickup"] = motion
        if ((readiness_grip is None and motion["min_travel_fraction"] < MIN_PICKUP_FRACTION)
            or (readiness_grip is not None and not intact)) or not all(
                r["solver_two_pad"] and r["bottom"] >= .015 and r["object_rise_m"] >= .018
                and r["tcp"][2] - ref["tcp"][2] >= .018 and
                np.linalg.norm((r["centre"] - r["tcp"]) - (ref["centre"] - ref["tcp"])) <= .02
                for r in hold[-11:]):
            reasons.append("lift_failed")
    elif readiness_grip is None:
        response = item["squeeze"] = marker_response(report, case["markers"])
        if (response["compression_fraction"] is None or response["compression_fraction"] < MIN_COMPRESSION
                or response["recovery_fraction"] is None or response["recovery_fraction"] < MIN_RECOVERY):
            reasons.append("squeeze_response")
    stable = "failed" if stability else "passed"
    metrics = {"sample_count": len(trace), "peak_abs_strain": peak_strain, "peak_abs_beam_stress_n": peak_stress,
               "peak_pad_contact_force_n": peak_force, "tail_max_beam_strain_span": span,
               "squeeze_incremental_strain": deformation, "released": released,
               "object_broken_beams": previous[0], "arm_broken_beams": previous[1], "two_pad_squeeze_samples": len(loaded)}
    metrics.update(fracture_history(raw, asset))
    return {**item, "stable": stable, "status": "failed" if reasons or stability else "passed",
            "native": {"metrics": metrics, "reasons": stability + reasons,
                       "gates": {"native_load": "passed", "stability": stable,
                                 "interaction": "failed" if reasons else "passed"}}}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9-]{0,63}", value)


def validate(suite):
    if not isinstance(suite, dict) or suite.get("schema") != "openbeam.tissue-actions/1":
        raise ValueError("expected openbeam.tissue-actions/1")
    assets, cases = suite["assets"], suite["cases"]
    if not isinstance(assets, dict) or not assets or not isinstance(cases, list) or not cases:
        raise ValueError("declare assets and at least one case")
    for name, spec in assets.items():
        if not identifier(name) or not isinstance(spec, dict):
            raise ValueError("invalid asset ID or specification")
        if set(spec) == {"assembly"}:
            source = spec["assembly"]
        elif "material" in spec and not set(spec) - {"material", "damping_ratio", "failure_strain"}:
            source = spec["material"]
            damping = spec.get("damping_ratio", .25)
            strain = spec.get("failure_strain")
            if type(damping) not in (int, float) or not 0 <= damping <= 1:
                raise ValueError(f"{name}: damping_ratio must be in [0, 1]")
            if strain is not None and (type(strain) not in (int, float) or not math.isfinite(strain) or strain <= 0):
                raise ValueError(f"{name}: failure_strain must be finite and positive")
        else:
            raise ValueError(f"{name}: declare one material or assembly")
        if not isinstance(source, str) or not source:
            raise ValueError(f"{name}: missing source path")
    names = set()
    for case in cases:
        if not isinstance(case, dict) or set(case) - {"id", "asset", "action", "control", "markers"}:
            raise ValueError("unexpected case fields")
        name, asset, action = case["id"], case["asset"], case["action"]
        if not identifier(name) or name in names or not identifier(asset) or asset not in assets:
            raise ValueError(f"invalid case, duplicate ID or missing asset: {name}")
        if action not in ("squeeze", "pickup", "drop") or ("assembly" in assets[asset] and action != "drop"):
            raise ValueError(f"{name}: unsupported action for asset")
        if case.get("control") not in (None, "fracture"):
            raise ValueError(f"{name}: unsupported expected control outcome")
        if action == "squeeze":
            marks = case.get("markers")
            if (not isinstance(marks, list) or len(marks) != 2 or not all(isinstance(n, str) for n in marks)
                    or marks[0] == marks[1]):
                raise ValueError(f"{name}: declare two distinct material markers")
        elif "markers" in case:
            raise ValueError(f"{name}: markers apply to squeeze only")
        names.add(name)


def _volume_mesh(shape, rest):
    if not isinstance(shape, (list, tuple)) or len(shape) != 3 or any(type(v) is not int or not 1 <= v <= 9 for v in shape):
        raise ValueError("invalid voxel lattice shape")
    nx, ny, nz = shape
    keys = [f"f{x}{y}{z}" for x in range(nx + 1) for y in range(ny + 1) for z in range(nz + 1)]
    if set(rest) != set(keys):
        raise ValueError("measured lattice differs from the authored node grid")
    index = {k: i for i, k in enumerate(keys)}
    tetrahedra = []
    for cell in itertools.product(range(nx), range(ny), range(nz)):
        for axes in itertools.permutations(range(3)):
            v = list(cell)
            tet = [index["f%d%d%d" % tuple(v)]]
            for axis in axes:
                v[axis] += 1
                tet.append(index["f%d%d%d" % tuple(v)])
            tetrahedra.append(tet)

    tetrahedra = np.asarray(tetrahedra)
    original = _signed_volumes(keys, tetrahedra, rest)
    if (original == 0).any():
        raise ValueError("degenerate source tetrahedron or invalid volume")
    return keys, tetrahedra, original


def _signed_volumes(keys, tetrahedra, points):
    if len(points) != len(keys) or not all(n in points for n in keys):
        raise ValueError("measured lattice differs from the authored node grid")
    coordinates = np.asarray([points[n] for n in keys], dtype=float)
    if coordinates.shape != (len(keys), 3) or not np.isfinite(coordinates).all():
        raise ValueError("invalid material node position")
    t = coordinates[tetrahedra]
    signed = np.linalg.det(t[:, 1:] - t[:, :1]) / 6.
    if not np.isfinite(signed).all():
        raise ValueError("invalid tetrahedral volume")
    return signed


def _ratios(measured, original):
    ratio = measured / original
    if not np.isfinite(ratio).all():
        raise ValueError("invalid relative volume")
    return ratio


def _volume_summary(original, measured, ratio):
    return {"tetrahedra": len(original), "rest_volume_m3": float(abs(original).sum()),
            "measured_volume_m3": float(abs(measured).sum()),
            "volume_change_fraction": float(abs(measured).sum() / abs(original).sum() - 1.),
            "inverted_fraction": float((ratio < 0).mean()), "collapsed_tetrahedra": int((ratio == 0).sum())}


def volume_integrity(shape, rest, observed):
    """Measure absolute volume and orientation via the six Freudenthal tetrahedra of each cell."""
    keys, tetrahedra, original = _volume_mesh(shape, rest)
    measured = _signed_volumes(keys, tetrahedra, observed)
    return _volume_summary(original, measured, _ratios(measured, original))


def grasp_volumes(shape, rest, initial, samples):
    """Keep the endpoint scores and locate folds at each recorded native observation."""
    keys, tetrahedra, original = _volume_mesh(shape, rest)
    settled = _signed_volumes(keys, tetrahedra, initial["nodes"])
    ratio = _ratios(settled, original)
    endpoints = {"settled": _volume_summary(original, settled, ratio)}
    first_fold = None
    worst = None
    folded = 0
    for index, sample in enumerate(itertools.chain([None], samples), start=-1):
        if sample is not None:
            measured = _signed_volumes(keys, tetrahedra, sample["body"]["nodes"])
            ratio = _ratios(measured, original)
            if index == len(samples) - 1:
                endpoints["end"] = _volume_summary(original, measured, ratio)
        tet = int(ratio.argmin())
        minimum = float(ratio[tet])
        if worst is None or minimum < worst["signed_volume_ratio"]:
            worst = {"sample_index": None if sample is None else index,
                     "phase": "settled" if sample is None else sample["phase"],
                     "nodes": [keys[k] for k in tetrahedra[tet]], "signed_volume_ratio": minimum}
        if minimum <= 0:
            folded += 1
            if first_fold is None:
                first_fold = worst.copy()
    return endpoints, {"observations": len(samples) + 1, "nonpositive_observations": folded,
                       "first_nonpositive": first_fold, "minimum": worst}


def approach_clearance(initial, samples, labels, pad_groups):
    """Measure signed horizontal space on each jaw before the first observed arm/specimen contact.

    Record each pad's vertical overlap separately. Reference planes stay fixed at the
    settled specimen so subsequent displacement cannot improve the measured approach.
    """
    settled = initial["nodes"]
    reference = np.asarray(list(settled.values()), dtype=float)
    axes = []
    for name in ("f100", "f010"):
        if name in settled and "f000" in settled:
            edge = np.subtract(settled[name], settled["f000"])[:2]
            length = np.linalg.norm(edge)
            if length >= 1e-6:
                axes.append(edge / length)
    if not axes:
        return None
    axis = min(axes, key=lambda v: np.ptp(reference[:, :2] @ v))
    projection = reference[:, :2] @ axis
    low, high = float(projection.min()), float(projection.max())
    bottom, top = reference[:, 2].min(), reference[:, 2].max()
    groups = [sorted(group) for group in pad_groups]
    names = ("fixed", "moving")
    minimum = {name: None for name in names}
    last_free = None
    free_descent_samples = 0
    overlap_counts = dict.fromkeys(names, 0)
    first_touch = {"phase": "settled", "sample_index": None} if not labels[0]["released"] else None
    for index, sample in enumerate(samples):
        phase = sample["phase"]
        if first_touch is not None:
            break
        step = sample["state"]["physics_step"]
        if not labels[index + 1]["released"]:
            first_touch = {"phase": phase, "sample_index": index, "physics_step": step}
            break
        if phase != "descend":
            continue
        points = sample["body"]["pads"]
        patches = [np.asarray([points[n] for n in group]) for group in groups]
        overlaps = {name: bool(p[:, 2].min() <= top and p[:, 2].max() >= bottom)
                    for name, p in zip(names, patches)}
        extents = [p[:, :2] @ axis for p in patches]
        left = int(extents[1].mean() < extents[0].mean())
        clearances = {names[left]: float(low - extents[left].max()),
                      names[1 - left]: float(extents[1 - left].min() - high)}
        free_descent_samples += 1
        last_free = {"sample_index": index, "physics_step": step, "clearance_m": clearances,
                     "height_overlap": overlaps}
        for name, distance in clearances.items():
            if not overlaps[name]:
                continue
            overlap_counts[name] += 1
            if minimum[name] is None or distance < minimum[name]["clearance_m"]:
                minimum[name] = {"sample_index": index, "physics_step": step, "clearance_m": distance}
    return {"settled_axis_xy": axis.tolist(), "settled_span_m": high - low,
            "free_descent_samples": free_descent_samples, "height_overlap_samples_by_pad": overlap_counts,
            "minimum_at_specimen_height_by_pad": minimum, "last_free_sample": last_free,
            "first_observed_contact": first_touch}


def marker_response(report, markers):
    """Measure opposing material marker separation under loaded jaws and after release."""
    a, b = markers

    def width(body):
        left, right = body["nodes"][a], body["nodes"][b]
        if (len(left) != 3 or len(right) != 3 or
                not all(type(v) in (float, int) and math.isfinite(v) for v in (*left, *right))):
            raise ValueError("invalid material marker coordinates")
        return math.dist(left, right)

    baseline = width(report["initial_object"])
    if baseline == 0:
        raise ValueError("coincident settled material markers")
    loaded = [width(r["body"]) for r in report["samples"] if r["phase"] in ("close", "hold")
              and r["label"]["solver_two_pad"] and min(r["label"]["solver_pad_force_n"].values()) > 0]
    tail = report["samples"][-TAIL_SAMPLES:]
    min_width = min(loaded) if loaded else None
    delta = baseline - min_width if loaded else None
    # Count both residual shortening and rebound overshoot throughout the final unloaded window.
    residual = max(abs(width(row["body"]) - baseline) for row in tail)
    return {"markers": markers, "baseline_m": baseline, "loaded_min_m": min_width, "loaded_samples": len(loaded),
            "compression_fraction": delta / baseline if loaded else None, "tail_max_width_error_m": residual,
            "recovery_fraction": 1. - residual / delta if loaded and delta > 0 else None}


def pickup_response(report):
    """Object rise held during the last 0.5 s at the teacher's 50 mm commanded height."""
    held = [s["label"] for s in report["samples"] if s["phase"] == "lift_hold"][-TAIL_SAMPLES:]
    if len(held) != TAIL_SAMPLES:
        raise ValueError("pickup hold window is incomplete")
    rises = [r["object_rise_m"] for r in held]
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in rises):
        raise ValueError("missing native pickup displacement")
    return {"commanded_travel_m": PICKUP_TRAVEL_M, "hold_samples": len(held), "min_rise_m": min(rises),
            "min_travel_fraction": min(rises) / PICKUP_TRAVEL_M}


def summarize(plan, rows):
    per_action, stable, controls = {}, {}, Counter()
    for case in plan["suite"]["cases"]:
        name = case["id"]
        if name not in plan["selected"]:
            continue
        item = rows[name]
        if case.get("control"):
            native = item.get("native", {})
            breaks = (native.get("drop_measurements", {}).get("final_broken_beams") if case["action"] == "drop"
                      else native.get("metrics", {}).get("object_broken_beams"))
            reasons = native.get("contact_reasons" if case["action"] == "drop" else "reasons", ())
            confirmed = (native.get("gates", {}).get("native_load") == "passed"
                         and item["status"] == "failed" and "broken_beams" in reasons
                         and type(breaks) is int and breaks > 0)
            controls["confirmed" if confirmed else "unconfirmed"] += 1
        else:
            counter = per_action.setdefault(case["action"], Counter())
            counter[item["status"]] += 1
            stable.setdefault(case["asset"], []).append(item["stable"])
    totals = sum(per_action.values(), Counter())
    def rates(counts):
        total = sum(counts.values())
        return {**{k: counts[k] for k in ("passed", "failed", "unmeasured")}, "total": total,
                "success_rate": counts["passed"] / total if total else None}
    return {"scope": "full" if len(rows) == len(plan["suite"]["cases"]) else "selected",
            "action_runs": rates(totals), "per_action": {k: rates(v) for k, v in per_action.items()},
            "stable_assets": rates(Counter("failed" if "failed" in v else
                                    "unmeasured" if "unmeasured" in v else "passed" for v in stable.values())),
            "fracture_controls": {"total": controls.total(), "confirmed": controls["confirmed"]},
            "passed": totals["passed"] == sum(totals.values()) and not controls["unconfirmed"]}


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def repair_inputs(archive, raw, source_map, damping, failure):
    """Fingerprint the scene, including every effective beam property except the proposed damping coefficient."""
    prefix = "vehicles/so101_foam/"
    actor_file = prefix + "so101_foam.jbeam"
    params_file = prefix + "tissue_parameters.json"
    with ZipFile(archive) as z:
        names = z.namelist()
        check(len(names) == len(set(names)), "duplicate package members")
        check(sum(f.file_size for f in z.infolist()) < 128 * 1024 ** 2, "oversize tissue package")
        params = member(z, params_file)
        effective_map = member(z, prefix + "tissue_material.json")
        wanted = {"damping_ratio": damping, "failure_strain": failure,
                  "material_map_sha256": hashlib.sha256(canonical(source_map)).hexdigest()}
        check(canonical(effective_map) == canonical(source_map) and params == wanted and raw["tissue"] == wanted,
              "raw/packaged material map or damping/strength parameters differ from receipt")
        actor = member(z, actor_file)
        frozen = {name: hashlib.sha256(z.read(name)).hexdigest() for name in names if name not in (params_file, actor_file)}
    props, effective, dampers = {}, [], []
    rows = actor["so101_foam"]["beams"]
    check(rows[0] == ["id1:", "id2:"], "unexpected tissue beam header")
    for row in rows[1:]:
        if isinstance(row, dict):
            props.update(row)
        else:
            effective.append([row, {k: v for k, v in props.items() if k != "beamDamp"}])
            dampers.append(props.get("beamDamp"))
    actor["so101_foam"]["beams"] = effective
    frozen[actor_file] = hashlib.sha256(canonical(actor)).hexdigest()
    return hashlib.sha256(canonical(frozen)).hexdigest(), hashlib.sha256(canonical(dampers)).hexdigest()


def score_readiness(run):
    receipt = read_json(bounded(run, "readiness.json"))
    check(receipt["schema"] == "openbeam.tissue-readiness/1", "unknown native readiness receipt")
    lift = receipt["require_lift"]
    action = "squeeze_lift_release" if lift else "supported_squeeze_release"
    check(type(lift) is bool and receipt["action"] == action, "readiness action mismatch")
    grip, failure = number(receipt["grip_target_rad"]), receipt["failure_strain"]
    authored = number(receipt["authored_damping_ratio"])
    check(-.1745 <= grip <= 1 and 0 <= authored <= 1 and (failure is None or number(failure) > 0),
          "invalid readiness authoring parameters")
    check(receipt["tail_samples"] == TAIL_SAMPLES and receipt["maximum_tail_beam_strain_span"] == .02,
          "unsupported readiness protocol")
    attempts = receipt["attempts"]
    check(isinstance(attempts, list) and 1 <= len(attempts) <= 2, "invalid readiness attempt count")
    scored = []
    for i, attempt in enumerate(attempts, 1):
        folder = f"attempt-{i:02}"
        result = {"attempt": i}
        try:
            material = bounded(run, "material-map.json")
            check(digest(material) == receipt["map_sha256"], "material-map.json digest mismatch")
            source_map = read_json(material)
            damping = number(attempt["damping_ratio"])
            check(0 <= damping <= 1, "invalid attempt damping ratio")
            archive = bounded(run, attempt["package"])
            path = bounded(run, attempt["report"])
            check(archive.parent == bounded(run, folder) and path == bounded(run, folder, "native", "grasp-report.json"),
                  "attempt evidence belongs to another attempt")
            asset = read_material(archive, expected_body="so101_foam", for_native_run=True)
            raw = read_json(path)
            check(raw["package_sha256"] == asset["package_sha256"] == attempt["package_sha256"],
                  "native and submitted attempt package digests differ")
            hosts = {k: raw[k] for k in ("executable_sha256", "terrain_sha256")}
            check(all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in hosts.values()),
                  "missing native host or terrain identity")
            frozen, dampers = repair_inputs(archive, raw, source_map, damping, failure)
            measured = grasp_result(raw, {"action": "pickup" if lift else "squeeze"}, asset, archive,
                                    readiness_grip=grip)
            result.update(measured, hosts=hosts, fixed_inputs_sha256=frozen, beam_damping_sha256=dampers,
                          package_sha256=asset["package_sha256"], raw=path.relative_to(run).as_posix(),
                          raw_sha256=digest(path), damping_ratio=damping)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError, BadZipFile) as error:
            result.update(status="unmeasured", stable="unmeasured", reason=str(error))
        scored.append(result)
    repair = {"status": "not_attempted", "verified": None}
    if len(scored) == 2:
        before, after = scored
        if "unmeasured" in (before["status"], after["status"]):
            repair = {"status": "unmeasured", "verified": None}
        else:
            matched = before["hosts"] == after["hosts"] and before["fixed_inputs_sha256"] == after["fixed_inputs_sha256"]
            verified = (matched and before["native"]["reasons"] == ["post_release_motion"] and after["status"] == "passed"
                        and before["damping_ratio"] == authored < after["damping_ratio"] == .25
                        and before["beam_damping_sha256"] != after["beam_damping_sha256"])
            repair = {"status": "verified" if verified else "not_verified", "verified": verified,
                      "matched_host_scene_and_material": matched}
    final = scored[-1]["status"]
    return {"schema": "v2e.tissue-readiness-score/1", "scope": "readiness_trial", "status": final,
            "passed": final == "passed", "action": action, "grip_target_rad": grip, "failure_strain": failure,
            "map_sha256": receipt["map_sha256"], "marker_response": "unmeasured", "attempts": scored, "repair": repair}


def apply_volume_witness(run, case, plan, asset, material, archive, raw, result):
    """In a v2 capture, judge the signed material against the live solver's own events."""
    receipt = plan.get("native_volume_logs", {}).get(case["id"])
    if not material.get("signed_volume_guard", False):
        check(receipt is None, "unexpected volume evidence for a material without the guard")
        return
    check(material["signed_volume_guard"] is True, "invalid signed-volume material flag")
    module = f"vehicles/{asset['body']}/lua/tissue_volume.lua"
    with ZipFile(archive) as z:
        check(z.namelist().count(module) == 1 and z.getinfo(module).file_size > 0,
              "missing or ambiguous native signed-volume module")
    check(isinstance(receipt, dict) and receipt.get("raw_sha256") == result["raw_sha256"],
          "missing native volume receipt or action evidence digest mismatch")
    drop = case["action"] == "drop"
    log = bounded(run, "cases", case["id"], *(("native",) if drop else ()),
                  "home", "My Games", "Rigs of Rods", "logs", "RoR.log")
    keys, indices, _ = _volume_mesh(material["shape_xyz"], asset["nodes"])
    tetrahedra = {tuple(keys[i] for i in tet) for tet in indices}
    actor = raw["actor_id"] if drop else raw["initial_object"]["contact"]["object_actor"]
    last = raw["samples"][-1] if drop else raw["samples"][-1]["state"]
    witness = read_volume_witness(log, receipt.get("log_sha256"), asset["body"], actor,
                                  asset["nodes"], tetrahedra, last["physics_steps"])
    breaks = (result["native"]["drop_measurements"]["final_broken_beams"] if drop
              else result["native"]["metrics"]["object_broken_beams"])
    check(not witness["deactivated_tetrahedra"] or breaks > 0,
          "native material deactivation without an observed beam fracture")
    result["native_volume"] = witness
    if witness["refusal"] is not None or witness["first_nonpositive"] is not None or witness["unresolved_checkpoint_gap"]:
        # A known fold is a physical rejection. A refused force law leaves
        # the requested material response unmeasured.
        folded = witness["first_nonpositive"] is not None
        state = "failed" if folded or result["stable"] == "failed" else "unmeasured"
        result["stable"] = state
        if result["status"] != "failed":
            result["status"] = state
        native = result["native"]
        native["gates"]["stability"] = state
        reason = "native_volume_inversion" if folded else "native_volume_refused"
        if not folded and witness["refusal"] is None:
            reason = "native_volume_checkpoint_unavailable"
        native["contact_reasons" if drop else "reasons"].append(reason)
        if drop:
            native["gates"]["drop_and_settle"] = state


def score_tissue_actions(run: Path) -> dict:
    """Score the selected cases in a native action capture using raw immutable asset and observation data."""
    run = Path(run).resolve()
    plan_path = bounded(run, "plan.json")
    readiness = bounded(run, "readiness.json")
    if readiness.is_file():
        check(not plan_path.exists(), "ambiguous bundle has both a suite plan and a readiness receipt")
        return score_readiness(run)
    plan = read_json(plan_path)
    check(plan["schema"] in ("openbeam.tissue-action-run/1", "openbeam.tissue-action-run/2"),
          "expected native tissue action run plan")
    validate(plan["suite"])
    selected = plan["selected"]
    all_ids = {c["id"] for c in plan["suite"]["cases"]}
    check(isinstance(selected, list) and selected and len(set(selected)) == len(selected) and not set(selected) - all_ids,
          "invalid selected cases")
    hosts = plan["hosts"]
    check(set(hosts) == {"executable_sha256", "terrain_sha256"} and all(isinstance(v, str) and
          re.fullmatch("[0-9a-f]{64}", v) for v in hosts.values()), "invalid host or terrain identity")
    cases = {}
    for case in plan["suite"]["cases"]:
        if case["id"] not in selected:
            continue
        name = case["asset"]
        try:
            entry = plan["assets"][name]
            check(bool(entry.get("package_sha256")), entry.get("error", "missing prepared package"))
            spec = plan["suite"]["assets"][name]
            archive = bounded(run, "assets", name, "asset.zip")
            manifest = bounded(run, "assets", name, "objects.json") if "material" in spec else None
            asset = read_material(archive, manifest, for_native_run=True)
            check(asset["package_sha256"] == entry["package_sha256"], "prepared asset digest mismatch")
            if "material" in spec:
                with ZipFile(archive) as z:
                    parameters = member(z, "vehicles/so101_foam/tissue_parameters.json")
                    if plan["schema"] == "openbeam.tissue-action-run/2":
                        material = member(z, "vehicles/so101_foam/tissue_material.json")
                check(parameters["damping_ratio"] == spec.get("damping_ratio", .25)
                      and parameters["failure_strain"] == spec.get("failure_strain"), "asset material settings differ from plan")
            drop = case["action"] == "drop"
            path = bounded(run, "cases", case["id"], "contact.json" if drop else "grasp-report.json")
            raw = read_json(path)
            check(raw["package_sha256"] == asset["package_sha256"] and all(raw[k] == v for k, v in hosts.items()),
                  "native actor package, host or terrain differs from run inputs")
            result = drop_result(raw, asset) if drop else grasp_result(raw, case, asset, archive)
            result.update(package_sha256=asset["package_sha256"], raw=path.relative_to(run).as_posix(), raw_sha256=digest(path))
            if "material" in spec and plan["schema"] == "openbeam.tissue-action-run/2":
                apply_volume_witness(run, case, plan, asset, material, archive, raw, result)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError, BadZipFile) as error:
            result = {"status": "unmeasured", "stable": "unmeasured", "reason": str(error)}
        cases[case["id"]] = result
    return {"schema": "v2e.tissue-action-score/1", "cases": cases, **summarize(plan, cases)}
