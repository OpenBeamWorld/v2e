# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Attribute the robot contacts of a RoboSimReady demo replay to links, geoms and grasp phases.

The released report gives the largest forbidden contact force and the top-level bodies touched.
:func:`attribute_contacts` takes every robot contact read after a replay physics step and reports which link
touched which geom, when, where and how hard, and whether the released free-space check counts it.
:func:`instrumented_replay` reads those contacts from the released evaluator's own replay and judges the
replay with the released metrics. The evaluator is imported from a checkout and its files stay unchanged.

The replay follows the held-out robot log, so a report is evaluation evidence. It explains a verdict and
must never be an input to a reconstruction.

    python -m openbeam_v2e.score.robosimready_contacts EPISODE SUBMISSION OUT.json --stock PATH --data PATH
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from openbeam_v2e.schema import jsonio

SCHEMA = "v2e.robosimready-demo-contacts/1"
EVENTS = ("closing", "settled", "opening", "reopened")
PHASES = ("approach", "closing", "holding", "releasing", "retreat")
RELEASE_STEPS = 3  # log steps after the fingers reopen during which the released check still exempts the moved object
HOLDING = ("_pad", "_follower")  # body-name parts of the released Panda rig's holding links
_DATA_VARIABLE = "ROBOSIMREADY_DATA"


@dataclass(frozen=True, slots=True)
class ContactRow:
    """One contact between a robot link and another body, read after one replay physics step."""
    physics_step: int  # replay physics step after the settle, from zero; contacts read after one step share it
    log_step: int  # log step whose sample the released replay folds this physics step into
    time_s: float  # replay time after the physics step, from the log's first stamp
    robot_body: str
    other_body: str  # top-level body of the touched geom
    other_geom: str
    force_n: float  # magnitude of the contact's normal force
    point: tuple[float, float, float]  # world frame, metres
    penetration_m: float  # overlap depth, negative while the geoms are apart inside the contact margin
    other_geom_type: str | None = None


def phase_of(step, events):
    """Name the grasp phase of a log step from the episode's gripper events."""
    if step < events["closing"]:
        return "approach"
    if step < events["settled"]:
        return "closing"
    if step < events["opening"]:
        return "holding"
    if step < events["reopened"] + RELEASE_STEPS:
        return "releasing"
    return "retreat"


def counted_by_stock(row, events, *, steps, listed, moved="moved", holding=HOLDING):
    """Return whether the released free-space check counts this contact's force.

    Any link on a listed body counts, except any link on the moved object from the closing step until
    ``RELEASE_STEPS`` after the fingers reopen, and the holding links on it before they close.
    """
    if row.other_body not in listed:
        return False
    if row.other_body != moved:
        return True
    if row.log_step < events["closing"]:
        return not any(part in row.robot_body for part in holding)
    return row.log_step >= min(events["reopened"] + RELEASE_STEPS, steps)


def _counted_then_hardest(group):
    hardest = group["peak_step_sum_n"]
    return (not group["counted_by_stock"], hardest is None, -(hardest or 0.), group["robot_body"],
            group["other_body"], group["other_geom"], PHASES.index(group["phase"]))


def attribute_contacts(rows, events, *, steps, listed, moved="moved", holding=HOLDING):
    """Group replay contacts by link, geom, phase and counted status, and total the force the released check counts.

    ``events`` holds the log steps at which the gripper starts closing, settles, starts opening and has
    reopened. ``steps`` is the log's length and ``listed`` names the top-level bodies the replay measures.
    A group's peak is its largest single contact, and ``peak_step_sum_n`` its largest sum within one physics
    step. Counted groups come first, each set ordered by that sum. The released value for a body sums its
    counted contacts within one physics step and keeps the largest step. A contact without a finite force
    is counted and supplies no force. With no counted force the peak stays unavailable.
    """
    try:
        events = {name: events[name] for name in EVENTS}
    except (KeyError, TypeError):
        raise ValueError("demo replay events need closing, settled, opening and reopened") from None
    if any(type(value) is not int or value < 0 for value in (*events.values(), steps)) or steps < 1:
        raise ValueError("invalid demo replay event steps")
    listed = tuple(listed)
    groups, seen, group_sums, body_sums = {}, {}, {}, {}
    total = unmeasured = 0
    for row in rows:
        if type(row.log_step) is not int or not 0 <= row.log_step < steps:
            raise ValueError("contact row lies outside the log")
        total += 1
        counted = counted_by_stock(row, events, steps=steps, listed=listed, moved=moved, holding=holding)
        phase = phase_of(row.log_step, events)
        key = (row.robot_body, row.other_body, row.other_geom, phase, counted)
        group = groups.get(key)
        if group is None:
            group = groups[key] = {
                "robot_body": row.robot_body, "other_body": row.other_body, "other_geom": row.other_geom,
                "other_geom_type": row.other_geom_type, "phase": phase, "counted_by_stock": counted,
                "contacts": 0, "physics_steps": 0, "first_step": row.log_step, "last_step": row.log_step,
                "peak_n": None, "peak_step": None, "peak_time_s": None, "peak_point": None,
                "peak_penetration_m": None, "peak_step_sum_n": None}
            seen[key], group_sums[key] = set(), {}
        group["contacts"] += 1
        group["first_step"] = min(group["first_step"], row.log_step)
        group["last_step"] = max(group["last_step"], row.log_step)
        seen[key].add(row.physics_step)
        if not math.isfinite(row.force_n):
            unmeasured += 1
            continue
        if group["peak_n"] is None or row.force_n > group["peak_n"]:
            group.update(peak_n=row.force_n, peak_step=row.log_step, peak_time_s=row.time_s,
                         peak_point=list(row.point), peak_penetration_m=row.penetration_m)
        group_sums[key][row.physics_step] = group_sums[key].get(row.physics_step, 0.) + row.force_n
        if counted:
            entry = body_sums.setdefault((row.other_body, row.physics_step), [0., row.log_step, row.time_s])
            entry[0] += row.force_n
    for key, group in groups.items():
        group["physics_steps"] = len(seen[key])
        group["peak_step_sum_n"] = max(group_sums[key].values(), default=None)
    by_body = {}
    for (body, _), (newtons, step, time_s) in body_sums.items():
        if body not in by_body or newtons > by_body[body]["force_n"]:
            by_body[body] = {"force_n": newtons, "step": step, "time_s": time_s}
    by_body = dict(sorted(by_body.items(), key=lambda item: (-item[1]["force_n"], item[0])))
    worst = next(iter(by_body), None)
    peak = dict.fromkeys(("body", "force_n", "step", "time_s")) if worst is None else {"body": worst, **by_body[worst]}
    return {"contacts": total, "unmeasured_contacts": unmeasured, "stock_forbidden_peak": peak,
            "stock_forbidden_peak_by_body": by_body, "attribution": sorted(groups.values(), key=_counted_then_hardest),
            "unlisted_bodies_touched": sorted({g["other_body"] for g in groups.values() if g["other_body"] not in listed})}


def _load_stock(stock_src, data_root):
    """Import the released evaluator from its checkout, bound to one data root for the life of the process."""
    root, data = Path(stock_src).resolve(), Path(data_root).resolve()
    source = next((p for p in (root / "src", root) if (p / "robosimready" / "__init__.py").is_file()), None)
    if source is None:
        raise ValueError("stock_src holds no robosimready package")
    if not data.is_dir():
        raise ValueError("data_root is not a directory")
    previous, known = os.environ.get(_DATA_VARIABLE), set(sys.path)
    os.environ[_DATA_VARIABLE] = str(data)  # the evaluator fixes its data paths when it is first imported
    sys.path.insert(0, str(source))
    try:
        import mujoco
        from robosimready.common import io
        from robosimready.evaluation.demos import metrics, mujoco_replay, recording
        from robosimready.evaluation.demos.controls import RELATIONS, mjcf_facts
        from robosimready.evaluation.demos.evaluate import mujoco_objects
        from robosimready.evaluation.demos.rules import violations
    except ImportError as exc:
        raise ValueError(f"the released MuJoCo replay cannot be imported: {exc}") from exc
    finally:
        # The evaluator also puts one of its folders on the path. Its imported modules need neither entry.
        sys.path[:] = [entry for entry in sys.path if entry in known or not Path(entry).resolve().is_relative_to(source)]
        if previous is None:
            os.environ.pop(_DATA_VARIABLE, None)
        else:
            os.environ[_DATA_VARIABLE] = previous
    if Path(io.__file__).resolve().parents[2] != source or Path(io.DATA).resolve() != data:
        raise ValueError("this process already imported another RoboSimReady evaluator or data root")
    return SimpleNamespace(mujoco=mujoco, metrics=metrics, replay=mujoco_replay, recording=recording, relations=RELATIONS,
                           mjcf_facts=mjcf_facts, mujoco_objects=mujoco_objects, violations=violations)


def _recording_drive(stock, recording, original, rows):
    """Return Robot.drive followed by a read of the contacts of every physics step the released replay samples.

    The settle before the log and the tail after its last sample are left out, as in the released verdict.
    Each physics step joins the log step the released loop samples next.
    """
    import numpy as np

    mujoco, step_s = stock.mujoco, stock.replay.STEP_S
    settle_steps = int(inspect.signature(stock.replay.replay).parameters["settle_s"].default / step_s)
    stamps = [float(stamp) for stamp in recording.time]
    force = np.zeros(6)
    bodies, geoms = {}, {}
    calls = sampled = physics_step = 0
    start = None

    def body_name(model, body):
        if body not in bodies:
            bodies[body] = model.body(body).name
        return bodies[body]

    def geom_facts(model, geom):
        if geom not in geoms:
            kind = mujoco.mjtGeom(int(model.geom_type[geom])).name.replace("mjGEOM_", "").lower()
            geoms[geom] = model.geom(geom).name or f"geom{geom}", kind
        return geoms[geom]

    def drive(self, joints, velocities, opening):
        nonlocal calls, sampled, physics_step, start
        before = self.data.time
        original(self, joints, velocities, opening)
        calls += 1
        if calls <= settle_steps:
            return
        if start is None:
            start = before
        while sampled < len(stamps) and before - start >= stamps[sampled] - step_s / 2:
            sampled += 1
        if sampled == len(stamps):
            return
        m, d = self.model, self.data
        for index in range(d.ncon):
            contact = d.contact[index]
            first, second = int(contact.geom1), int(contact.geom2)
            pair = int(m.geom_bodyid[first]), int(m.geom_bodyid[second])
            ours = [body for body in pair if body in self.robot_bodies]
            if len(ours) != 1:
                continue
            other, touched = (pair[1], second) if pair[0] == ours[0] else (pair[0], first)
            mujoco.mj_contactForce(m, d, index, force)
            name, kind = geom_facts(m, touched)
            rows.append(ContactRow(
                physics_step=physics_step, log_step=sampled, time_s=d.time - start, robot_body=body_name(m, ours[0]),
                other_body=body_name(m, int(m.body_rootid[other])), other_geom=name, other_geom_type=kind,
                force_n=abs(float(force[0])), point=tuple(float(x) for x in contact.pos), penetration_m=-float(contact.dist)))
        physics_step += 1

    return drive


def _geometry(stock, recording, log, events, ids, bottom):
    """Grasp and release geometry from the log, the rays and the replayed scene's first sample."""
    model, moved = log["robot"].model, ids.index("moved")
    settled, opening = events["settled"], events["opening"]
    grasp = stock.recording.pad_center(recording, settled)
    release = stock.recording.pad_center(recording, opening)
    frame = stock.recording.pose_matrices(recording.flange[settled])[0][:3, :3]
    predicted = float(release[2] - (grasp[2] - bottom))
    over = [(ray["a"] ** 2 + ray["b"] ** 2, min(hit["target"])) for ray, hit in zip(log["rays"], log["hits"])
            if ray["kind"] == "release" and hit.get("target")]
    surface = float(release[2] - min(over)[1]) if over else None
    boxes = {}
    for index, name in enumerate(ids):
        if name == "world":
            continue
        body, local = model.body(name).id, log["object_corners"][name]
        corners = (stock.metrics.world_corners(local, log["object_position"][0, index], log["object_quaternion"][0, index])
                   if len(local) else None)
        boxes[name] = {"min": None if corners is None else corners.min(0), "max": None if corners is None else corners.max(0),
                       "geoms": int(model.body_geomnum[body]), "free": bool(model.body_jntnum[body])}
    return {"events": events, "steps": len(recording.time),
            "logged_opening_m": float(recording.rig.opening(recording.grip[settled])),
            "grasp_center": grasp, "closing_axis": frame[:, 1], "approach_axis": frame[:, 2], "release_point": release,
            "moved_start": log["object_position"][0, moved], "moved_at_settled": log["object_position"][settled, moved],
            "moved_final": log["final_position"][moved], "moved_bottom_z_start": bottom,
            "predicted_bottom_z_at_release": predicted, "target_surface_z_under_release": surface,
            "release_z_signed_error_m": None if surface is None else surface - predicted, "bodies": boxes}


def _plain(value):
    """Convert arrays and NumPy scalars to JSON values. A non-finite number becomes None."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist") and callable(value.tolist):
        return _plain(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def instrumented_replay(episode, submission, *, stock_src, data_root):
    """Replay one demo submission with the released evaluator and attribute every robot contact.

    ``stock_src`` is a checkout of the released evaluator or its ``src`` directory, and ``data_root`` the
    evaluator's data directory. The ``v2e.robosimready-demo-contacts/1`` report carries the released status.
    A scored scene adds the three released verdict rows, the attribution and the grasp and release geometry.
    The scene is admitted by the released rules and appearance is not rendered. One replay runs at a time:
    ``Robot.drive`` is wrapped for its duration and restored afterwards.
    """
    stock = _load_stock(stock_src, data_root)
    if episode not in stock.relations:
        raise ValueError(f"{episode} is not an episode of the evaluator's configs/demos.json")
    folder = Path(submission).resolve()
    scene = folder / "scene.xml"
    report = {"schema": SCHEMA, "status": "scored", "episode": episode, "submission": str(submission), "engine": "mujoco",
              "engine_version": stock.mujoco.__version__, "relation": stock.relations[episode]["relation"], "passed": False}
    if not scene.is_file():
        return {**report, "status": "no_scene", "error": "no scene.xml"}
    if not (folder / "objects.json").is_file():
        return {**report, "status": "rejected", "rejected": ["no objects.json"]}
    recording = stock.recording.Recording.load(episode)
    try:
        broken = stock.violations(stock.mjcf_facts(scene))
    except (ValueError, OSError, SyntaxError) as error:
        return {**report, "status": "unloadable", "error": str(error)}
    if broken:
        return {**report, "status": "rejected", "rejected": broken}
    try:
        ids, found = stock.mujoco_objects(folder)
        stock.replay.Robot(stock.replay.rig_of(recording), scene=scene)
    except (ValueError, KeyError, OSError) as error:
        return {**report, "status": "unloadable", "error": str(error)}
    if found:
        return {**report, "status": "rejected", "rejected": found}

    rows = []
    original = stock.replay.Robot.drive
    stock.replay.Robot.drive = _recording_drive(stock, recording, original, rows)
    started = time.perf_counter()
    try:
        log = stock.replay.replay(recording, scene=scene, objects=[{"id": i} for i in ids])
    finally:
        stock.replay.Robot.drive = original
    seconds = time.perf_counter() - started

    metrics, entry = stock.metrics, stock.relations[episode]
    moved = log["object_ids"].index("moved")
    bottom = float(metrics.world_corners(log["object_corners"]["moved"], log["object_position"][0, moved],
                                         log["object_quaternion"][0, moved])[:, 2].min())
    outcome = metrics.replay_outcome(recording, log, entry["relation"])
    if "rotation_deg" in entry:
        outcome["rotation"] = metrics.rotation(log, entry["rotation_deg"], log["object_points"]["moved"])
        outcome["pass"] = outcome["pass"] and outcome["rotation"]["pass"]
    contact_points = metrics.contact_points(recording, log["rays"], log["hits"], bottom)
    free = metrics.free_space(recording, log)
    verdict = {"contact_points": bool(contact_points["pass"]), "free_space": bool(free["pass"]),
               "replay_outcome": bool(outcome["pass"])}
    events = {name: int(step) for name, step in stock.recording.contact_events(recording).items()}
    attributed = attribute_contacts(rows, events, steps=len(recording.time), listed=ids,
                                    holding=tuple(log["robot"].rig.holding))
    report.update(
        passed=all(verdict.values()), verdict=verdict, contact_points=contact_points, free_space=free,
        replay_outcome=outcome, settle=log["settle"], diverged=log["diverged"], object_ids=ids, **attributed,
        # Zero when the attributed contacts reproduce the number the released verdict is judged on.
        stock_peak_difference_n=abs((attributed["stock_forbidden_peak"]["force_n"] or 0.) - free["max_contact_force_n"]),
        geometry=_geometry(stock, recording, log, events, ids, bottom), replay_seconds=seconds)
    return _plain(report)


def main(argv=None):
    """Write one attribution report. Exit 0 once it is written, whatever the scene's status, and 2 for unusable inputs."""
    parser = argparse.ArgumentParser(
        prog="python -m openbeam_v2e.score.robosimready_contacts",
        description="Replay one RoboSimReady demo submission with the released evaluator and report which robot link "
                    "touched which geom, when, where and how hard. The report is evaluation evidence.")
    parser.add_argument("episode", help="episode identifier in the evaluator's configs/demos.json")
    parser.add_argument("submission", help="submission directory holding scene.xml and objects.json")
    parser.add_argument("out", help="JSON file receiving the report")
    parser.add_argument("--stock", required=True, metavar="PATH", help="checkout of the released RoboSimReady evaluator")
    parser.add_argument("--data", required=True, metavar="PATH", help="the evaluator's data directory (its ROBOSIMREADY_DATA)")
    args = parser.parse_args(argv)
    try:
        report = instrumented_replay(args.episode, args.submission, stock_src=args.stock, data_root=args.data)
    except (ValueError, OSError) as exc:
        print(f"robosimready_contacts: {exc}", file=sys.stderr)
        return 2
    jsonio.dump(report, args.out)
    summary = {key: report.get(key) for key in ("episode", "status", "passed", "verdict", "stock_forbidden_peak")}
    print(json.dumps({"out": str(args.out), **summary}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
