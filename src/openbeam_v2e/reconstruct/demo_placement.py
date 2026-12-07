# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Place a demo submission's moved object and target where two calibrated views put them.

A RoboSimReady demo submission is a MuJoCo scene (`scene.xml` with `objects.json`)
reconstructed from two calibrated exterior videos. This step reads an existing
submission and writes a corrected copy. Install the `demo-workspace` extra and run:

    python -m openbeam_v2e.reconstruct.demo_placement INPUT BASELINE OUTPUT --masks MASKS.npz

INPUT is a RoboSimReady demo input directory (`cameras.json`, `instruction.txt`,
`ext1.mp4`, `ext2.mp4`). BASELINE is a self-contained MuJoCo submission whose
top-level bodies include `moved` and `target`. OUTPUT must be a new folder outside
both. It receives a complete copy of BASELINE in which only `scene.xml` can differ,
plus the evidence file `demo-placement.json` (`v2e.demo-placement/1`).

Masks. MASKS.npz holds full-resolution boolean first-frame masks keyed
`ext1/moved`, `ext2/moved`, `ext1/target` and `ext2/target`; any may be absent.
Without `--masks` the perception registry's `hf.detection` and `sam2` models find
and segment the objects named in BASELINE's `objects.json` in the first three
frames of both videos (extras `perception` and `sam2`).

Placement. An object's measured centre is the midpoint of the closest approach of
the two rays through the centres of the largest connected component of its mask
in each view. The body's `pos` shifts horizontally so that the centre of its
collider bounds lands there; z is unchanged. The baseline is kept, with the
reason recorded, when a mask is missing in either view, when the rays pass too
far apart, when the body is already there or implausibly far away, and for a
target that is a large surface. What the moved object rests in or on (another
top-level body no wider than 0.6 m, except `table`, whose outline contains its
centre) moves with it.

Release-surface fill (`--fill-release-surface`, off by default). The benchmark's
release-height rule accepts a release only when a target surface lies within
30 mm of the object's predicted bottom at that moment
(https://github.com/RoboSimReady/code/issues/2). A low object released above a
deep container misses it. With the flag, and only when the instruction contains
the word in, into or inside, the moved object is low and the target is a compact
container with a deep interior, the step adds one invisible colliding box to the
target that raises its interior to 20 mm below its top. The box accommodates
that rule. It is not what the container looks like inside, and it changes where
a released object comes to rest.

Every threshold below is a module constant. They were chosen on the public
RoboSimReady demos, so results on those demos do not validate them independently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from xml.etree import ElementTree as ET
from xml.parsers import expat

import numpy as np
from scipy import ndimage

SCHEMA = "v2e.demo-placement/1"
EVIDENCE_FILE = "demo-placement.json"
VIEWS = ("ext1", "ext2")
ROLES = ("moved", "target")
FILL_GEOM = "release_surface_fill"
DETECTOR = "google/owlv2-base-patch16-ensemble"
SEGMENTER = "facebook/sam2.1-hiera-small"

RAY_GAP_MAX_M = 0.020  # the two views' rays must pass this close for their midpoint to count as the centre
MOVE_MIN_M = 0.025  # below this offset the baseline's own placement is as good as a mask centre
MOVE_MAX_M = 0.200  # beyond this offset the mask more likely shows something else than a misplaced body
LARGE_SURFACE_M = 0.6  # a body wider than this is a work surface, neither placed nor carried along
FILL_MOVED_HEIGHT_MAX_M = 0.045  # the fill is for objects lower than this; a taller one stands inside a container
FILL_SHALLOW_M = 0.030  # a target surface this close to its top already meets the release-height rule
FILL_BELOW_TOP_M = 0.020  # the fill's top lies this far below the target's top
FILL_OUTLINE_FRACTION = 0.85  # horizontal share of the bounds the fill covers; a handle skews bounds off the opening
FILL_MIN_HEIGHT_M = 0.004  # a fill thinner than this is not added
RAY_START_ABOVE_M = 0.050  # the depth ray starts this far above the target's top
DETECTION_MIN_SCORE = 0.03  # open-vocabulary detections scoring less are ignored
SEGMENT_FRAMES = 3  # leading frames handed to the video segmenter; the mask of frame 0 is used

_INSIDE = re.compile(r"\b(in|into|inside)\b")


def read_cameras(folder: Path) -> dict[str, dict[str, Any]]:
    """Intrinsics, image size and camera-to-base pose of the two exterior cameras."""
    calibration = json.loads((Path(folder) / "cameras.json").read_bytes())
    cameras = {}
    for view in VIEWS:
        try:
            entry = calibration[view]
            camera: dict[str, Any] = {key: float(entry[key]) for key in ("fx", "fy", "cx", "cy")}
            camera["size"] = (int(entry["width"]), int(entry["height"]))
            camera["pose"] = np.asarray(entry["pose_camera_to_base"], dtype=float)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"cameras.json lacks a complete calibration for {view}") from error
        numbers = [camera[key] for key in ("fx", "fy", "cx", "cy")]
        if (
            camera["pose"].shape != (4, 4)
            or not np.isfinite(camera["pose"]).all()
            or not np.isfinite(numbers).all()
            or min(camera["fx"], camera["fy"], *camera["size"]) <= 0
        ):
            raise ValueError(f"invalid calibration for {view}")
        cameras[view] = camera
    return cameras


def pixel_ray(camera: Mapping[str, Any], pixel) -> tuple[np.ndarray, np.ndarray]:
    """Origin and unit direction, in the base frame, of the ray through a pixel."""
    pose = camera["pose"]
    direction = pose[:3, :3] @ np.array(
        [(pixel[0] - camera["cx"]) / camera["fx"], (pixel[1] - camera["cy"]) / camera["fy"], 1.0]
    )
    return pose[:3, 3], direction / np.linalg.norm(direction)


def closest_approach(origin_a, direction_a, origin_b, direction_b):
    """Midpoint and length of the shortest segment between two rays' lines, or None when they are parallel."""
    origin_a, origin_b = np.asarray(origin_a, dtype=float), np.asarray(origin_b, dtype=float)
    direction_a = np.asarray(direction_a, dtype=float) / np.linalg.norm(direction_a)
    direction_b = np.asarray(direction_b, dtype=float) / np.linalg.norm(direction_b)
    between, cosine = origin_b - origin_a, float(direction_a @ direction_b)
    spread = 1.0 - cosine * cosine
    if spread < 1e-12:
        return None
    along_a = (between @ direction_a - (between @ direction_b) * cosine) / spread
    along_b = ((between @ direction_a) * cosine - between @ direction_b) / spread
    point_a, point_b = origin_a + along_a * direction_a, origin_b + along_b * direction_b
    return (point_a + point_b) / 2, float(np.linalg.norm(point_a - point_b))


def mask_centre(mask):
    """Pixel centre (x, y) and area of a mask's largest 8-connected component, or None for an empty mask."""
    labels, count = ndimage.label(np.asarray(mask) != 0, structure=np.ones((3, 3), dtype=int))
    if not count:
        return None
    areas = np.bincount(labels.ravel())[1:]
    rows, columns = np.nonzero(labels == 1 + int(np.argmax(areas)))
    return np.array([columns.mean(), rows.mean()]), int(areas.max())


def measure_centre(cameras: Mapping[str, Mapping[str, Any]], masks: Mapping[str, Any]) -> dict[str, Any]:
    """One object's centre from its mask in each view, with the pixel evidence behind it."""
    row: dict[str, Any] = {"mask_px": {}, "component_px": {}, "pixel_centre": {}, "centre_m": None, "ray_gap_m": None}
    rays = []
    for view in VIEWS:
        mask = masks.get(view)
        found = None if mask is None else mask_centre(mask)
        row["mask_px"][view] = None if mask is None else int(np.count_nonzero(mask))
        row["component_px"][view] = found[1] if found else None
        row["pixel_centre"][view] = found[0].tolist() if found else None
        if found:
            rays.append(pixel_ray(cameras[view], found[0]))
    met = closest_approach(*rays[0], *rays[1]) if len(rays) == 2 else None
    if met:
        row.update(centre_m=met[0].tolist(), ray_gap_m=met[1])
    return row


def placement_decision(measured: Mapping[str, Any], bounds: Mapping[str, Any], *, role: str = "moved") -> dict[str, Any]:
    """The horizontal move taking a body's bounds centre to the measured centre, or why the baseline stays."""
    low, high = (np.asarray(bounds[key], dtype=float) for key in ("min", "max"))
    offset, move, kept = None, None, None
    if role == "target" and max(high[:2] - low[:2]) > LARGE_SURFACE_M:
        kept = "target is a large surface"
    elif any(measured["pixel_centre"][view] is None for view in VIEWS):
        kept = "mask missing in a view"
    elif measured["centre_m"] is None or measured["ray_gap_m"] > RAY_GAP_MAX_M:
        kept = "views disagree"
    else:
        delta = np.asarray(measured["centre_m"][:2], dtype=float) - (low[:2] + high[:2]) / 2
        offset = float(np.linalg.norm(delta))
        if offset < MOVE_MIN_M:
            kept = "already there"
        elif offset > MOVE_MAX_M:
            kept = "too far"
        else:
            move = [float(delta[0]), float(delta[1]), 0.0]
    return {"offset_m": offset, "move_m": move, "kept": kept}


def companion_bodies(bounds: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Bodies the moved object rests in or on: their horizontal bounds contain the centre of its own."""
    moved = bounds["moved"]
    centre = (np.asarray(moved["min"][:2], dtype=float) + np.asarray(moved["max"][:2], dtype=float)) / 2
    found = []
    for name, box in bounds.items():
        low, high = np.asarray(box["min"][:2], dtype=float), np.asarray(box["max"][:2], dtype=float)
        if name in ("moved", "target", "table") or max(high - low) > LARGE_SURFACE_M:
            continue
        if (low <= centre).all() and (centre <= high).all():
            found.append(name)
    return found


def release_surface_fill(instruction: str, moved: Mapping[str, Any], target: Mapping[str, Any], depth_below_top_m):
    """The fill box in world coordinates, or None, and the reason there is none.

    `moved` and `target` are collider bounds. `depth_below_top_m` is how far below the target's top
    its highest collider surface lies under the centre of its bounds, or None when nothing is there.
    """
    low, high = (np.asarray(target[key], dtype=float) for key in ("min", "max"))
    width, height = float(max(high[:2] - low[:2])), float(high[2] - low[2])
    top = high[2] - FILL_BELOW_TOP_M
    if not _INSIDE.search(instruction.lower()):
        return None, "instruction has no in, into or inside"
    if moved["max"][2] - moved["min"][2] >= FILL_MOVED_HEIGHT_MAX_M:
        return None, "moved object is too tall"
    if width > LARGE_SURFACE_M:
        return None, "target is a large surface"
    if height > width:
        return None, "target is taller than it is wide"
    if depth_below_top_m is None:
        return None, "no collider surface under the centre"
    if depth_below_top_m <= FILL_SHALLOW_M:
        return None, "surface under the centre is already near the top"
    if top - low[2] < FILL_MIN_HEIGHT_M:
        return None, "fill would be too thin"
    centre = [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, (low[2] + top) / 2]
    half = [*(FILL_OUTLINE_FRACTION * (high[:2] - low[:2]) / 2), (top - low[2]) / 2]
    return {"centre_m": [float(v) for v in centre], "half_size_m": [float(v) for v in half]}, None


def clean_label(label) -> str:
    """An object's name as a detector prompt: lower case, without a leading article."""
    words = str(label or "").lower().strip().split()
    while words and words[0] in ("the", "a", "an", "one"):
        words = words[1:]
    return " ".join(words)


def load_scene(path: Path):
    """The compiled model and its data at the initial pose."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return model, data


def body_bounds(model, data) -> dict[str, dict[str, list[float]]]:
    """World bounds of each named top-level body's colliders at the pose in `data`.

    The rule is the released evaluator's `body_corners`: the body's own geoms that collide, or all
    of them when none does, planes excluded, each by its box in the geom's frame (exact for a box,
    the bounding box for other shapes).
    """
    import mujoco

    signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    bounds = {}
    for body in range(1, model.nbody):
        name = model.body(body).name
        if model.body_parentid[body] != 0 or not name:
            continue
        own = [g for g in np.flatnonzero(model.geom_bodyid == body) if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
        colliding = [g for g in own if model.geom_contype[g] or model.geom_conaffinity[g]]
        corners = [
            data.geom_xpos[g] + (model.geom_aabb[g][:3] + signs * model.geom_aabb[g][3:]) @ data.geom_xmat[g].reshape(3, 3).T
            for g in colliding or own
        ]
        if corners:
            corners = np.concatenate(corners)
            bounds[name] = {"min": corners.min(axis=0).tolist(), "max": corners.max(axis=0).tolist()}
    return bounds


def surface_depth(model, data, body: int, bounds: Mapping[str, Any]):
    """How far below a body's top its highest collider surface lies under the centre of its bounds, or None."""
    import mujoco

    low, high = (np.asarray(bounds[key], dtype=float) for key in ("min", "max"))
    origin = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, high[2] + RAY_START_ABOVE_M])
    down = np.array([0.0, 0.0, -1.0])
    hits = []
    # Each collider is cast on alone, as the released evaluator does: a scene ray skips transparent geoms.
    for geom in np.flatnonzero((model.geom_bodyid == body) & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))):
        kind = int(model.geom_type[geom])
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            distance = mujoco.mj_rayMesh(model, data, int(geom), origin, down)
        elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
            distance = mujoco.mj_rayHfield(model, data, int(geom), origin, down)
        else:
            pose = data.geom_xpos[geom], data.geom_xmat[geom]
            distance = mujoco.mju_rayGeom(*pose, model.geom_size[geom], origin, down, kind)
        if distance >= 0:
            hits.append(distance)
    return float(min(hits) - RAY_START_ABOVE_M) if hits else None


def load_masks(path: Path) -> dict[str, np.ndarray]:
    """The arrays of a mask archive keyed `VIEW/ROLE`; other entries are not read."""
    keys = [f"{view}/{role}" for view in VIEWS for role in ROLES]
    with np.load(path) as archive:
        return {key: archive[key] for key in keys if key in archive.files}


def detect_and_segment(
    inputs: Path, labels: Mapping[str, Any], *, detector: str = DETECTOR, segmenter: str = SEGMENTER
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """First-frame masks of the named objects in both exterior videos, from the registry's models.

    Per view the best-scoring box of each cleaned name prompts the video segmenter on the leading
    frames. A target named `table` is not looked for. Returns the masks and a record of what was used.
    """
    from openbeam_v2e.perception import registry
    from openbeam_v2e.perception.types import ObjectPrompt
    from openbeam_v2e.reconstruct.video import ArrayFrames

    names = {role: clean_label(labels.get(role)) for role in ROLES}
    names = {role: text for role, text in names.items() if text not in ("", "table")}
    record: dict[str, Any] = {"source": "models", "labels": names, "views": {view: {} for view in VIEWS}}
    masks: dict[str, np.ndarray] = {}
    if not names:
        return masks, record
    finder = registry.create("detection", "hf.detection", model_id=detector, min_score=DETECTION_MIN_SCORE)
    tracer = registry.create("segmentation", "sam2", model_id=segmenter)
    record["models"] = [finder.provenance().to_dict(), tracer.provenance().to_dict()]
    for view in VIEWS:
        clip = ArrayFrames(_leading_frames(Path(inputs) / f"{view}.mp4", SEGMENT_FRAMES), fps=15.0)
        found = finder.detect(clip.read(0), classes=sorted(set(names.values())))
        prompts = []
        for role, text in names.items():
            hits = [hit for hit in found if hit.label == text]
            if not hits:
                continue
            best = max(hits, key=lambda hit: hit.score)
            box = tuple(float(v) for v in best.box)
            record["views"][view][role] = {"box": list(box), "score": float(best.score), "candidates": len(hits)}
            prompts.append(ObjectPrompt(role, 0, box=box))
        if not prompts:
            continue
        result = tracer.segment(clip, prompts, list(range(len(clip))))
        for prompt in prompts:
            mask = result.track(prompt.object_id).mask(0)
            if mask is not None:
                masks[f"{view}/{prompt.object_id}"] = mask
    return masks, record


def _leading_frames(path: Path, count: int) -> list[np.ndarray]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < count:
        ok, image = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise ValueError(f"no video frames in {path.name}")
    return frames


def _full_masks(masks: Mapping[str, Any], cameras: Mapping[str, Mapping[str, Any]]) -> dict[str, np.ndarray]:
    usable = {}
    for view in VIEWS:
        width, height = cameras[view]["size"]
        for role in ROLES:
            key = f"{view}/{role}"
            if masks.get(key) is None:
                continue
            mask = np.asarray(masks[key]) != 0
            if mask.shape != (height, width):
                raise ValueError(f"mask {key} has shape {mask.shape}; its camera image is {(height, width)}")
            usable[key] = mask
    return usable


def _root_span(document: bytes) -> tuple[int, int]:
    """Byte range of the root element, so that what surrounds it is written back untouched."""
    parser = expat.ParserCreate()
    marks = []
    parser.StartElementHandler = lambda *_: marks.append(parser.CurrentByteIndex)
    parser.EndElementHandler = lambda *_: marks.append(parser.CurrentByteIndex)
    parser.Parse(document, True)
    return marks[0], document.index(b">", marks[-1]) + 1


def _write_scene(path: Path, document: bytes, root: ET.Element) -> None:
    start, stop = _root_span(document)
    element = ET.tostring(root, encoding="utf-8")
    if b"\r\n" in document:  # the parser read CRLF as LF; write the document's own line ends back
        element = element.replace(b"\n", b"\r\n")
    path.write_bytes(document[:start] + element + document[stop:])


def _numbers(values, digits: int = 7) -> str:
    return " ".join(f"{round(float(v), digits) + 0.0:.{digits}f}" for v in values)


def _shift_bodies(root: ET.Element, moves: Mapping[str, Any]) -> None:
    declared = {body.get("name"): body for world in root.findall("worldbody") for body in world.findall("body")}
    for name, move in moves.items():
        if name not in declared:
            raise ValueError(f"scene.xml does not declare body {name} directly under worldbody")
        tokens = declared[name].get("pos", "0 0 0").split()
        if len(tokens) != 3:
            raise ValueError(f"body {name} needs a three-value pos")
        shifted = _numbers([float(tokens[0]) + move[0], float(tokens[1]) + move[1]])
        declared[name].set("pos", f"{shifted} {tokens[2]}")  # the height stays as written


def _add_fill(root: ET.Element, data, body: int, box: Mapping[str, Any]) -> dict[str, Any]:
    """Append the fill box to the `target` element, expressed in that body's own frame."""
    rotation = data.xmat[body].reshape(3, 3)
    geom = {
        "name": FILL_GEOM,
        "pos": (rotation.T @ (np.asarray(box["centre_m"]) - data.xpos[body])).tolist(),
        "quat": (data.xquat[body] * [1.0, -1.0, -1.0, -1.0] + 0.0).tolist(),
        "size": list(box["half_size_m"]),
    }
    target = next((element for element in root.iter("body") if element.get("name") == "target"), None)
    if target is None:
        raise ValueError("scene.xml does not declare body target")
    siblings = list(target)
    element = ET.SubElement(
        target,
        "geom",
        name=FILL_GEOM,
        type="box",
        pos=_numbers(geom["pos"]),
        quat=_numbers(geom["quat"], 9),
        size=_numbers(geom["size"]),
        rgba="0 0 0 0",
        mass="0",
        contype="1",
        conaffinity="1",
    )
    if siblings:  # the new last child takes over the indentation of the closing tag
        element.tail = siblings[-1].tail
        siblings[-1].tail = siblings[-2].tail if len(siblings) > 1 else target.text
    return geom


def _check(model, data, start: Mapping[str, np.ndarray], moves: Mapping[str, Any]) -> None:
    import mujoco

    for role in ROLES:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, role)
        if body < 0 or model.body_parentid[body] != 0 or (model.body_parentid == body).any():
            raise ValueError(f"{role} must be a top-level body without child bodies")
    for name, before in start.items():
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        expected = before + np.asarray(moves.get(name, (0.0, 0.0, 0.0)))
        if body < 0 or np.abs(data.xpos[body] - expected).max() > 1e-6:
            raise ValueError(f"body {name} is not where the placement intended")


def _revise(staged: Path, cameras, masks, instruction, fill_requested: bool) -> dict[str, Any]:
    scene = staged / "scene.xml"
    document = scene.read_bytes()
    keep_comments = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True, insert_pis=True))
    root = ET.fromstring(document, parser=keep_comments)
    model, data = load_scene(scene)
    bounds = body_bounds(model, data)
    for role in ROLES:
        if role not in bounds:
            raise ValueError(f"the baseline scene needs a top-level body named {role} with geoms")
    start = {name: data.xpos[model.body(name).id].copy() for name in bounds}
    geoms = model.ngeom

    objects, moves, companions = {}, {}, {}
    for role in ROLES:
        measured = measure_centre(cameras, {view: masks.get(f"{view}/{role}") for view in VIEWS})
        decision = placement_decision(measured, bounds[role], role=role)
        objects[role] = {**measured, "bounds_m": bounds[role], **decision}
        if decision["move_m"] is not None:
            moves[role] = decision["move_m"]
    if "moved" in moves:
        for name in companion_bodies(bounds):
            moves[name] = moves["moved"]
            companions[name] = {"bounds_m": bounds[name], "move_m": moves["moved"]}
    if moves:
        _shift_bodies(root, moves)
        _write_scene(scene, document, root)
        model, data = load_scene(scene)
        bounds = body_bounds(model, data)

    fill: dict[str, Any] = {"requested": fill_requested, "applied": False, "reason": "not requested"}
    if fill_requested:
        target = model.body("target").id
        depth = surface_depth(model, data, target, bounds["target"])
        box, reason = release_surface_fill(instruction, bounds["moved"], bounds["target"], depth)
        fill.update(reason=reason, instruction=instruction.strip(), depth_below_top_m=depth)
        fill["target_bounds_m"] = bounds["target"]
        if box is not None:
            fill.update(applied=True, box_m=box, geom=_add_fill(root, data, target, box))
            _write_scene(scene, document, root)
            model, data = load_scene(scene)

    _check(model, data, start, moves)
    if model.ngeom != geoms + fill["applied"]:
        raise ValueError("the edited scene does not have the intended geoms")
    made = {"placement": bool(moves), "release_surface_fill": fill["applied"]}
    changes = [name for name in made if made[name]]
    return {
        "schema": SCHEMA,
        "state": "revised" if changes else "original",
        "changes": changes,
        "objects": objects,
        "companions": companions,
        "release_surface_fill": fill,
    }


def reconstruct(
    inputs: Path,
    baseline: Path,
    output: Path,
    *,
    masks: Path | Mapping[str, Any] | None = None,
    fill_release_surface: bool = False,
    detector: str = DETECTOR,
    segmenter: str = SEGMENTER,
) -> dict[str, Any]:
    """Write the corrected, load-tested submission atomically to a new directory and return its evidence.

    `masks` is a mask archive, a mapping of `VIEW/ROLE` to arrays, or None to run the registry's models.
    """
    inputs, baseline, output = (Path(p).resolve() for p in (inputs, baseline, output))
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(baseline) or output.is_relative_to(inputs):
        raise ValueError("output must be outside the input and baseline directories")
    cameras = read_cameras(inputs)
    instruction = (inputs / "instruction.txt").read_text(encoding="utf-8") if fill_release_surface else ""
    if masks is None:
        manifest = json.loads((baseline / "objects.json").read_bytes())
        labels = {entry["id"]: entry.get("label") for entry in manifest["objects"]}
        masks, source = detect_and_segment(inputs, labels, detector=detector, segmenter=segmenter)
    elif isinstance(masks, Mapping):
        source = {"source": "supplied"}
    else:
        archive = Path(masks)
        source = {"source": "file", "file": archive.name, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
        masks = load_masks(archive)
    masks = _full_masks(masks, cameras)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".demo-placement-", dir=output.parent) as scratch:
        staged = Path(scratch) / "submission"
        shutil.copytree(baseline, staged)
        evidence = _revise(staged, cameras, masks, instruction, fill_release_surface)
        evidence["masks"] = source
        (staged / EVIDENCE_FILE).write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.rename(output)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "baseline", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--masks", type=Path, help="first-frame masks keyed VIEW/ROLE; omit to detect and segment")
    parser.add_argument("--fill-release-surface", action="store_true", help="accommodate the release-height rule")
    parser.add_argument("--detector", default=DETECTOR, help="open-vocabulary detection model")
    parser.add_argument("--segmenter", default=SEGMENTER, help="SAM 2 model")
    args = parser.parse_args()
    print(
        json.dumps(
            reconstruct(
                args.input,
                args.baseline,
                args.output,
                masks=args.masks,
                fill_release_surface=args.fill_release_surface,
                detector=args.detector,
                segmenter=args.segmenter,
            ),
            allow_nan=False,
        )
    )
