# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Read the signed-volume material's native 2 kHz event stream from its owned game log."""
from __future__ import annotations

import hashlib
import math
import re


_FIELDS = re.compile(
    r"reason=(\S+) tets=(\d+) nodes=(\d+) steps=(\d+) loaded=(\d+) brokenTets=(\d+) "
    r"minJ=(\S+) maxCriterion=(\S+) maxInternalN=(\S+) refused=([01])"
)


def read_volume_witness(log, expected_digest, body, actor_id, nodes, tetrahedra, final_world_step):
    """Validate the actor, cumulative measurements and each full 2,000-active-tick checkpoint."""
    if not isinstance(expected_digest, str) or not re.fullmatch(r"[a-f0-9]{64}", expected_digest):
        raise ValueError("missing native volume log identity")
    prefix = f"[RoR|BeamNG|VehicleLua] actor='{body}.jbeam' I openbeam_tissue_volume: tissueVolume "
    actor_created = re.compile(r"\[RoR\|Diag\] actor_created instance_id=(\d+) .*?vehicle='"
                               + re.escape(body) + r"\.jbeam' .*?physics_step=(\d+)\b")
    hasher = hashlib.sha256()
    created = None
    bound = False
    heartbeat = tick = loaded = broken = 0
    minimum, max_criterion, max_force = 1., 0., 0.
    first_fold = refusal = None
    with log.open("rb") as stream:
        for raw in stream:
            hasher.update(raw)
            line = raw.decode("utf-8", errors="replace").rstrip()
            registration = actor_created.search(line)
            if registration:
                if created is not None or int(registration[1]) != actor_id:
                    raise ValueError("native volume log actor differs from recorded interaction")
                created = int(registration[2])
            if prefix not in line:
                continue
            event = _FIELDS.fullmatch(line.partition(prefix)[2])
            if event is None:
                raise ValueError("malformed native volume event")
            reason = event[1]
            nt, nn, step, active, fractures = map(int, event.group(2,3,4,5,6))
            low, criterion, force = map(float, event.group(7,8,9))
            refused = event[10] == "1"
            if refused and not bound:
                raise ValueError(f"native volume initialization refused: {reason}")
            if refusal is not None and (reason != "beam-fracture" or not refused or step != tick):
                raise ValueError("native volume solver continued after refusal")
            if (nt != len(tetrahedra) or nn != len(nodes) or step < tick or not loaded <= active <= step
                    or not broken <= fractures <= nt or not all(map(math.isfinite, (low, criterion, force)))
                    or low > minimum or criterion < max_criterion or force < max_force):
                raise ValueError("native volume topology or cumulative measurements differ")
            if reason == "bound":
                if bound or step or active or low != 1 or criterion or force or refused:
                    raise ValueError("invalid or repeated native volume initialization")
                bound = True
            elif not bound:
                raise ValueError("unbound native signed-volume material")
            elif refused and refusal is None:
                refusal = {"active_tick":step, "reason":reason}
            elif reason == "native-ticks":
                if step != heartbeat + 2000:
                    raise ValueError("missing native volume checkpoint")
                heartbeat = step
            elif reason.startswith("first-nonpositive-"):
                names = tuple(reason.removeprefix("first-nonpositive-").split("-"))
                if names not in tetrahedra or first_fold is not None or low > 0:
                    raise ValueError("invalid first native volume crossing")
                first_fold = {"active_tick":step, "nodes":list(names), "signed_volume_ratio":low}
            elif reason != "beam-fracture":
                raise ValueError(f"unexpected native volume event: {reason}")
            if low <= 0 and first_fold is None:
                raise ValueError("missing first native volume crossing")
            tick, loaded, broken = step, active, fractures
            minimum, max_criterion, max_force = low, criterion, force
    if hasher.hexdigest() != expected_digest:
        raise ValueError("native volume log digest differs from capture")
    if created is None or not bound or (not heartbeat and not refusal):
        raise ValueError("missing native volume actor, binding or tick measurements")
    elapsed = final_world_step - created
    if elapsed < 0 or tick > elapsed + 1:
        raise ValueError("native volume active ticks exceed recorded world interval")
    checkpoint_gap = elapsed - tick >= 2000 and broken != len(tetrahedra) and refusal is None
    return {"log_sha256":expected_digest, "actor_id":actor_id, "world_step_created":created,
            "world_step_final_observation":final_world_step, "last_observed_active_tick":tick,
            "last_periodic_active_tick":heartbeat, "pressure_active_ticks":loaded,
            "unresolved_checkpoint_gap":checkpoint_gap,
            "deactivated_tetrahedra":broken, "tetrahedra":len(tetrahedra),
            "minimum_signed_volume_ratio":minimum, "peak_admission_criterion":max_criterion,
            "peak_internal_force_n":max_force, "first_nonpositive":first_fold, "refusal":refusal}
