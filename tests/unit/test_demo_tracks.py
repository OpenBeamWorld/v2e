# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Reading a demo's handling off two-view tracks: which candidate moves, where it starts, how it is carried.

Everything is synthetic: two calibrated cameras, tracks made by projecting a known path, masks made
by projecting known shapes, and stand-in models registered in place of the detector and SAM 2.
"""

import json
import runpy
import sys

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from openbeam_v2e.reconstruct import demo_tracks as tracks

SIZE = (640, 480)
START, OVER_TARGET = np.array([0.40, -0.05, 0.012]), np.array([0.62, 0.12, 0.060])
FRAMES = 60


def look_at(position, focus, focal=700.0):
    """A camera at `position` whose optical axis passes through `focus` (x right, y down, z forward)."""
    position = np.asarray(position, dtype=float)
    forward = np.asarray(focus, dtype=float) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
    pose[:3, 3] = position
    return {"fx": focal, "fy": focal, "cx": SIZE[0] / 2 - 0.5, "cy": SIZE[1] / 2 - 0.5, "width": SIZE[0], "height": SIZE[1], "pose_camera_to_base": pose.tolist()}


CALIBRATION = {"ext1": look_at((0.5, -0.9, 0.6), (0.5, 0.0, 0.0)), "ext2": look_at((1.3, 0.3, 0.7), (0.5, 0.0, 0.0))}


@pytest.fixture
def cameras(tmp_path):
    (tmp_path / "cameras.json").write_text(json.dumps(CALIBRATION))
    return tracks.read_cameras(tmp_path)


def pixel(view, point):
    camera = CALIBRATION[view]
    pose = np.array(camera["pose_camera_to_base"])
    local = (np.asarray(point, dtype=float) - pose[:3, 3]) @ pose[:3, :3]
    return np.array([camera["fx"] * local[0] / local[2] + camera["cx"], camera["fy"] * local[1] / local[2] + camera["cy"]])


def outline(view, points):
    """The mask of the convex outline of 3D points as one camera sees them."""
    pixels = np.array([pixel(view, p) for p in points])
    edges = ConvexHull(pixels).equations
    columns, rows = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    return (columns[..., None] * edges[:, 0] + rows[..., None] * edges[:, 1] + edges[:, 2] <= 0).all(axis=-1)


def carried(fall=True, lift_at=15):
    """Positions per frame: still, lifted 100 mm, carried over the target, lowered to 48 mm above the start, let go."""
    path = [START.copy() for _ in range(lift_at)]
    high = START + [0, 0, 0.100]
    path += [START + (high - START) * k / 10 for k in range(1, 11)]
    above = np.array([*OVER_TARGET[:2], high[2]])
    path += [high + (above - high) * k / 15 for k in range(1, 16)]
    path += [above + (OVER_TARGET - above) * k / 5 for k in range(1, 6)]
    rest = np.array([*OVER_TARGET[:2], 0.020 if fall else OVER_TARGET[2]])
    path += [rest.copy() for _ in range(FRAMES - len(path))]
    return np.array(path)


def series(view, path, area=400, hidden=()):
    out = []
    for index, point in enumerate(path):
        if index in hidden:
            out.append(None)
            continue
        x, y = pixel(view, point)
        out.append({"area": area, "centre": [float(x), float(y)], "box": [int(x - 10), int(y - 10), int(x + 10), int(y + 10)]})
    return out


def two_views(path, **more):
    return {"views": {view: {"size": list(SIZE), "kept": list(range(len(path))), "tracks": {"moved": series(view, path, **more)}} for view in tracks.VIEWS}}


TIMES = [k / 15 for k in range(FRAMES)]


# ---------------------------------------------------------------- which candidate moves


def test_a_mover_stays_put_at_first_and_then_travels_its_own_size_and_a_half():
    still = series("ext1", [START] * FRAMES)
    moving = series("ext1", carried())
    from_the_start = series("ext1", [START + [0.004 * k, 0, 0] for k in range(FRAMES)])  # as the robot does
    assert tracks.mover(still) is None and tracks.seen_to_move(still) == 0.0
    assert tracks.mover(from_the_start) is None and tracks.seen_to_move(from_the_start) > tracks.MOVES_SIZES
    found = tracks.mover(moving)
    assert found["peak"] > tracks.MOVES_SIZES and found["first"] == pytest.approx(pixel("ext1", START), abs=1e-6)
    assert tracks.mover(series("ext1", carried(), hidden=range(20, FRAMES))) is None  # seen in a third of the frames


def test_the_moved_object_is_the_pair_of_movers_that_starts_at_one_place_at_one_time(cameras):
    elsewhere = carried() + [0.15, 0.10, 0.0]  # another thing that moves in step, seen by the first view only
    apart = carried() + [-0.12, 0.14, 0.0]  # and one more, seen by the second view only
    back = np.array([*carried()[:30], *([START] * (FRAMES - 30))])  # at the same place, but it comes back while the object stays away
    candidates = {
        "ext1": {"moved:0": series("ext1", [START] * FRAMES), "moved:1": series("ext1", carried()), "moved:2": series("ext1", elsewhere)},
        "ext2": {"moved:0": series("ext2", apart), "moved:1": series("ext2", back), "moved:2": series("ext2", carried())},
    }
    choice = tracks.pick_moved(candidates, cameras)
    assert choice["pair"] == ["moved:1", "moved:2"]
    assert choice["start_m"] == pytest.approx(START, abs=1e-6) and choice["ray_gap_m"] < 1e-6 and choice["together"] > 0.9
    assert set(choice["movers"]["ext1"]) == {"moved:1", "moved:2"} and set(choice["movers"]["ext2"]) == {"moved:0", "moved:1", "moved:2"}
    assert tracks.moving_together(tracks.mover(candidates["ext1"]["moved:1"])["travel"], tracks.mover(candidates["ext2"]["moved:1"])["travel"]) < tracks.PAIR_TOGETHER_MIN
    only_one_view = tracks.pick_moved({"ext1": candidates["ext1"], "ext2": {"moved:0": series("ext2", [START] * FRAMES)}}, cameras)
    assert only_one_view["pair"] is None and only_one_view["movers"]["ext2"] == {}


def test_the_box_for_the_other_view_is_where_the_ray_meets_the_work_surface(cameras):
    box = tracks.other_view_box(cameras, "ext1", pixel("ext1", START), surface_height_m=START[2] - tracks.ABOVE_SURFACE_M, other="ext2")
    centre = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
    assert centre == pytest.approx(pixel("ext2", START), abs=1e-6) and box[2] - box[0] == 2 * tracks.OTHER_VIEW_BOX_PX
    assert tracks.other_view_box(cameras, "ext1", pixel("ext1", [5.0, 3.0, 0.0]), 0.0, "ext2") is None  # outside the other picture


def test_candidates_are_the_labels_boxes_first_then_general_ones_without_duplicates_or_large_boxes():
    from openbeam_v2e.perception.types import Detection

    found = [
        Detection((0, 0, 400, 300), "marker", 0.9),  # a quarter of the picture: not hand-sized
        Detection((100, 100, 140, 120), "tool", 0.8),
        Detection((300, 200, 340, 220), "marker", 0.3),
        Detection((302, 201, 341, 221), "marker", 0.2),  # the same thing again
        Detection((500, 50, 520, 90), "marker", 0.1),
    ]
    boxes = tracks.candidate_boxes(found, "marker", SIZE, count=3)
    assert [(b["label"], b["score"]) for b in boxes] == [("marker", 0.3), ("marker", 0.1), ("tool", 0.8)]
    assert len(tracks.candidate_boxes(found, "marker", SIZE, count=2)) == 2


# ---------------------------------------------------------------- what the tracks give


def test_start_and_resting_place_are_the_medians_of_the_still_frames(cameras):
    found = tracks.triangulated(two_views(carried()), cameras, "moved")
    assert found["frames"] == FRAMES and len(found["rows"]) == FRAMES and max(row["gap"] for row in found["rows"]) < 1e-6
    rest = tracks.rest_points(found["rows"], found["frames"])
    assert rest["start"] == pytest.approx(START, abs=1e-6) and rest["end"] == pytest.approx([*OVER_TARGET[:2], 0.020], abs=1e-6)
    assert rest["travel_m"] == pytest.approx(np.linalg.norm([0.22, 0.17, 0.008]), abs=1e-6) and rest["end_area_ratio"] == [1.0, 1.0]
    assert rest["end_frames"] == tracks.EDGE_FRAMES and rest["end_spread_m"] < 1e-6
    hidden_at_the_end = tracks.triangulated(two_views(carried(), hidden=range(40, FRAMES)), cameras, "moved")
    assert "end" not in tracks.rest_points(hidden_at_the_end["rows"], FRAMES)
    assert tracks.triangulated({"views": {"ext1": two_views(carried())["views"]["ext1"]}}, cameras, "moved") is None
    assert tracks.rest_points([], FRAMES) is None


def test_a_carried_path_gives_the_rise_the_travel_and_the_fall(cameras):
    found = tracks.triangulated(two_views(carried(fall=True)), cameras, "moved")
    path = tracks.carried_path(found["rows"], FRAMES, TIMES)
    assert path["status"] == "carried" and path["set_down"] is False
    assert path["grasp_m"] == pytest.approx(START, abs=1e-6) and path["release_m"] == pytest.approx(OVER_TARGET, abs=1e-6)
    assert path["rise_m"] == pytest.approx(0.048, abs=1e-6) and path["travel_m"] == pytest.approx([0.22, 0.17], abs=1e-6)
    assert path["drop_m"] == pytest.approx(0.040, abs=1e-6) and path["release_frame"] == 44 and path["rest_frame"] == 45


def test_an_object_set_down_is_released_at_the_first_frame_within_fifteen_millimetres_of_its_rest(cameras):
    found = tracks.triangulated(two_views(carried(fall=False)), cameras, "moved")
    path = tracks.carried_path(found["rows"], FRAMES, TIMES)
    assert path["status"] == "carried" and path["set_down"] is True and path["release_frame"] == 43
    assert path["rise_m"] == pytest.approx(0.0584, abs=1e-6) and path["drop_m"] == pytest.approx(0.0104, abs=1e-6)
    assert path["rest_m"] == pytest.approx(OVER_TARGET, abs=1e-6)


@pytest.mark.parametrize(
    "path, hidden, status",
    [
        (np.array([START] * FRAMES), (), "the object is not seen to rise"),
        (carried(), range(42, FRAMES), "the object is not seen at the end"),
        (carried(), range(8, FRAMES), "too few frames where both views hold the object"),
        (np.array([*carried()[:50], *(carried()[49] + [[0, 0, 0.004 * k] for k in range(1, 11)])]), (), "the track does not stay at the resting place"),
    ],
)
def test_a_carried_path_names_why_there_is_none(cameras, path, hidden, status):
    found = tracks.triangulated(two_views(path, hidden=hidden), cameras, "moved")
    assert tracks.carried_path(found["rows"], FRAMES, TIMES)["status"] == status


def rod_points(centre, yaw, half_length=0.05, radius=0.008):
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    side = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    ring = [radius * (np.cos(a) * side + np.sin(a) * np.array([0, 0, 1.0])) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    return [np.asarray(centre) + s * half_length * axis + offset for s in (-1, 1) for offset in ring]


@pytest.mark.parametrize("yaw_deg", [0.0, 40.0, 110.0])
def test_a_rods_axis_is_where_the_two_views_planes_meet(cameras, yaw_deg):
    centre, yaw = np.array([0.42, -0.03, 0.008]), np.radians(yaw_deg)
    rod = tracks.rod_axis(cameras, {view: outline(view, rod_points(centre, yaw)) for view in tracks.VIEWS})
    assert rod["status"] == "rod" and rod["tilt_deg"] < 3
    turn = np.degrees(np.arccos(abs(np.dot(rod["direction"], [np.cos(yaw), np.sin(yaw), 0.0]))))
    assert turn < 2 and np.linalg.norm(np.array(rod["centre_m"]) - centre) < 0.004
    assert rod["length_m"] == pytest.approx(0.100, abs=0.012) and rod["radius_m"] == pytest.approx(0.008, abs=0.0025)


def test_a_compact_object_or_a_missing_mask_gives_no_rod(cameras):
    corners = [np.array([0.42, -0.03, 0.02]) + 0.02 * np.array([a, b, c]) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    cube = {view: outline(view, corners) for view in tracks.VIEWS}
    assert tracks.rod_axis(cameras, cube)["status"] == "not long enough in either view"
    assert tracks.rod_axis(cameras, {"ext1": cube["ext1"]})["status"] == "mask missing in a view"
    assert tracks.rod_axis(cameras, {"ext1": cube["ext1"], "ext2": np.zeros(SIZE[::-1], dtype=bool)})["status"] == "mask missing in a view"


def test_frame_times_come_from_the_inputs_stamps_or_fifteen_a_second(tmp_path):
    view = {"kept": [0, 2, 4]}
    assert tracks.frame_times(tmp_path, view) == [0.0, 2 / 15, 4 / 15]
    (tmp_path / "timestamps.json").write_text(json.dumps({"ext1": [0.0, 0.07, 0.15, 0.21, 0.30]}))
    assert tracks.frame_times(tmp_path, view) == [0.0, 0.15, 0.30]


# ---------------------------------------------------------------- following with the registry's models


def box_around(point, half=12):
    return (float(point[0] - half), float(point[1] - half), float(point[0] + half), float(point[1] + half))


def disc(point, radius=11):
    columns, rows = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    return (columns - point[0]) ** 2 + (rows - point[1]) ** 2 <= radius * radius


def write_videos(cv2, folder, frames=FRAMES):
    for view, grey in (("ext1", 40), ("ext2", 210)):
        writer = cv2.VideoWriter(str(folder / f"{view}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, SIZE)
        assert writer.isOpened()
        for _ in range(frames):
            writer.write(np.full((SIZE[1], SIZE[0], 3), grey, dtype=np.uint8))
        writer.release()


def view_of(image):
    return "ext1" if image.mean() < 128 else "ext2"


def stand_ins(paths, seen_by_detector):
    """A detector that returns boxes around named things and a segmenter that follows whatever a box holds.

    `paths` maps a thing to its positions per frame; `seen_by_detector` maps each view to (thing, label, score) rows.
    """
    from openbeam_v2e.perception.interfaces import Detector, Segmenter
    from openbeam_v2e.perception.types import Detection, Segmentation

    calls = []

    class FakeDetector(Detector):
        name = "hf.detection"

        def detect(self, image, classes=None):
            view = view_of(image)
            calls.append(("detect", view, list(classes), dict(self.params)))
            return [Detection(box_around(pixel(view, paths[thing][0])), label, score) for thing, label, score in seen_by_detector[view] if label in classes]

    class FakeSegmenter(Segmenter):
        name = "sam2"

        def segment(self, video, prompts, frames, cameras=None):
            view = view_of(video.read(0))
            calls.append(("segment", view, [prompt.object_id for prompt in prompts]))
            result = Segmentation(*video.size)
            for prompt in prompts:
                middle = [(prompt.box[0] + prompt.box[2]) / 2, (prompt.box[1] + prompt.box[3]) / 2]
                thing = min(paths, key=lambda name: np.hypot(*(pixel(view, paths[name][0]) - middle)))
                if np.hypot(*(pixel(view, paths[thing][0]) - middle)) > 30:
                    continue  # the box holds nothing
                for frame in frames:
                    result.track(prompt.object_id).set(frame, disc(pixel(view, paths[thing][frame])))
            return result

    return FakeDetector, FakeSegmenter, calls


def run_follow(tmp_path, paths, seen, **options):
    cv2 = pytest.importorskip("cv2")
    from openbeam_v2e.perception import registry

    inputs = tmp_path / "input"
    inputs.mkdir()
    (inputs / "cameras.json").write_text(json.dumps(CALIBRATION))
    write_videos(cv2, inputs)
    detector, segmenter, calls = stand_ins(paths, seen)
    registry.register(detector)
    registry.register(segmenter)
    try:
        found, masks = tracks.follow(inputs, {"moved": "The marker", "target": "a white cup"}, **options)
    finally:
        registry.unregister("detection", "hf.detection")
        registry.unregister("segmentation", "sam2")
    return inputs, found, masks, calls


PATHS = {"marker": carried(), "decoy": np.array([START + [0.10, 0.12, 0.0]] * FRAMES), "cup": np.array([[*OVER_TARGET[:2], 0.04]] * FRAMES)}


def test_the_candidate_that_moves_in_both_views_becomes_the_moved_object(tmp_path):
    seen = {view: [("decoy", "marker", 0.9), ("marker", "marker", 0.4), ("cup", "white cup", 0.8)] for view in tracks.VIEWS}
    inputs, found, masks, calls = run_follow(tmp_path, PATHS, seen)
    asked = list(dict.fromkeys(["marker", *tracks.GENERAL_NAMES, "white cup"]))  # the label is also one of the general names
    assert calls[0] == ("detect", "ext1", asked, {"model_id": tracks.DETECTOR, "min_score": tracks.CANDIDATE_MIN_SCORE})
    assert calls[1] == ("segment", "ext1", ["moved:0", "moved:1", "target"])
    assert found["schema"] == tracks.SCHEMA and found["labels"] == {"moved": "marker", "target": "white cup"}
    assert found["moved_chosen_by"] == "moves in both views" and found["moved_choice"]["chosen"] == {"ext1": "moved:1", "ext2": "moved:1"}
    cameras = tracks.read_cameras(inputs)
    rows = tracks.triangulated(found, cameras, "moved")
    assert tracks.rest_points(rows["rows"], rows["frames"])["start"] == pytest.approx(START, abs=0.002)
    assert tracks.carried_path(rows["rows"], rows["frames"], tracks.frame_times(inputs, found["views"]["ext1"]))["rise_m"] == pytest.approx(0.048, abs=0.004)
    assert set(masks) == {"ext1/moved", "ext1/target", "ext2/moved", "ext2/target"}
    column, row = (round(float(v)) for v in pixel("ext2", START))
    assert masks["ext2/moved"][row, column]
    assert [model["model"] for model in found["models"]] == ["hf.detection", "sam2"]

    tracks.save(tmp_path / "out", found, masks)
    assert tracks.load(tmp_path / "out") == json.loads(json.dumps(found)) == tracks.load(tmp_path / "out" / tracks.TRACKS_FILE)
    with np.load(tmp_path / "out" / tracks.MASKS_FILE) as archive:
        assert set(archive.files) == set(masks) and archive["ext1/moved"].dtype == bool
    with pytest.raises(FileExistsError):
        tracks.save(tmp_path / "out", found, masks)


def test_a_mover_seen_in_one_view_is_looked_for_at_its_place_in_the_other(tmp_path):
    seen = {"ext1": [("decoy", "marker", 0.9), ("marker", "marker", 0.4)], "ext2": [("decoy", "marker", 0.9)]}
    _, found, masks, calls = run_follow(tmp_path, PATHS, seen, surface_height_m=START[2] - tracks.ABOVE_SURFACE_M)
    assert found["moved_chosen_by"] == "moves in one view, found by its place in the other"
    assert found["moved_choice"]["chosen"] == {"ext1": "moved:1", "ext2": "moved:found"} and calls[-1] == ("segment", "ext2", ["moved:found"])
    assert "ext2/moved" in masks and "target" not in found["views"]["ext1"]["tracks"]


def test_without_a_mover_the_labels_best_box_is_kept_and_the_record_says_so(tmp_path):
    seen = {view: [("decoy", "marker", 0.9)] for view in tracks.VIEWS}
    _, found, _, _ = run_follow(tmp_path, PATHS, seen, surface_height_m=0.0)
    assert found["moved_chosen_by"] == "best detection of the label (no candidate is seen to move)"
    assert found["moved_choice"]["chosen"] == {"ext1": "moved:0", "ext2": "moved:0"} and tracks.seen_to_move(found["views"]["ext1"]["tracks"]["moved"]) == 0.0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # runpy runs a module that is already imported
def test_command_follows_the_baselines_labels_and_writes_tracks_and_masks(tmp_path, monkeypatch, capsys):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    from openbeam_v2e.perception import registry

    inputs, baseline = tmp_path / "input", tmp_path / "baseline"
    inputs.mkdir()
    baseline.mkdir()
    (inputs / "cameras.json").write_text(json.dumps(CALIBRATION))
    write_videos(cv2, inputs)
    (baseline / "objects.json").write_text(json.dumps({"objects": [{"id": "moved", "label": "the marker"}, {"id": "target", "label": "table"}]}))
    (baseline / "scene.xml").write_text(
        '<mujoco><worldbody><body name="table" pos="0.5 0 -0.02"><geom type="box" size="0.4 0.4 0.02"/></body>'
        '<body name="moved" pos="0.4 -0.05 0.012"><freejoint/><geom type="sphere" size="0.012"/></body></worldbody></mujoco>'
    )
    assert tracks.surface_height(baseline) == pytest.approx(0.0)
    detector, segmenter, calls = stand_ins(PATHS, {view: [("marker", "marker", 0.5)] for view in tracks.VIEWS})
    registry.register(detector)
    registry.register(segmenter)
    monkeypatch.setattr(sys, "argv", ["demo_tracks", str(inputs), str(baseline), str(tmp_path / "out"), "--frames", "30"])
    try:
        runpy.run_module("openbeam_v2e.reconstruct.demo_tracks", run_name="__main__")
    finally:
        registry.unregister("detection", "hf.detection")
        registry.unregister("segmentation", "sam2")
    printed = json.loads(capsys.readouterr().out)
    assert printed == {"moved_chosen_by": "moves in both views", "views": {"ext1": ["moved"], "ext2": ["moved"]}}
    assert calls[0][2] == list(dict.fromkeys(["marker", *tracks.GENERAL_NAMES]))  # a target named table is not looked for
    assert len(tracks.load(tmp_path / "out")["views"]["ext1"]["kept"]) == 30
