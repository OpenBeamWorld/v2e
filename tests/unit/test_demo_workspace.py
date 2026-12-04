# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
mujoco = pytest.importorskip("mujoco")
from openbeam_v2e.reconstruct import demo_workspace as workspace


def setup_scene(tmp_path):
    observations = tmp_path / "input"
    observations.mkdir()
    baseline = tmp_path / "baseline"
    assets = baseline / "assets"
    assets.mkdir(parents=True)
    cv2.imwrite(str(assets / "table.png"), np.full((50, 50, 3), 180, "uint8"))
    (baseline / "README.md").write_text("Observed plane and object.\n")
    (baseline / "objects.json").write_text(
        '{"objects":[{"id":"target","label":"table"},{"id":"moved","label":"block"}]}'
    )
    (baseline / "scene.xml").write_text(
        '<mujoco><asset><texture name="rgb" type="2d" file="assets/table.png"/>'
        '<material name="wood" texture="rgb"/></asset><worldbody>'
        '<body name="target" pos="0 0 -.01"><geom name="support" type="box" size=".3 .3 .01" material="wood"/></body>'
        '<body name="moved" pos="0 0 .021"><freejoint/><geom size=".02"/></body>'
        "</worldbody></mujoco>"
    )
    return observations, baseline


def test_calibrated_table_texture_ignores_single_view_occluder():
    # These two parallel cameras see the same table one metre away. One is
    # translated 10 cm along local X, which shifts the texture ten pixels.
    cam1 = np.array([[100, 0, 60, 0], [0, 100, 60, 0], [0, 0, 1, 0]], dtype=float)
    cam2 = cam1.copy()
    cam2[0, 3] = -10
    y, x = np.indices((120, 120))
    image1 = np.stack([x + 50, y + 60, np.full_like(x, 125)], axis=2).astype("uint8")
    image2 = np.roll(image1, -10, axis=1)
    image2[56:64, 46:54] = [0, 255, 0]
    stable = np.ones((120, 120), "uint8")
    recovered = workspace.table_image(
        [(image1, stable, cam1), (image2, stable, cam2)], 1, np.array([[-0.25, -0.25], [0.25, 0.25]])
    )
    assert recovered is not None
    middle = tuple(n // 2 for n in recovered.shape[:2])
    # The eight-bit inpaint estimate may retain a small color gradient at
    # the boundary of the occluding patch.
    np.testing.assert_allclose(recovered[middle], [110, 120, 125], atol=8)
    assert int(recovered[-1, 0, 0]) < int(recovered[-1, -1, 0])
    assert int(recovered[0, 0, 1]) > int(recovered[-1, 0, 1])
    assert (
        workspace.table_image(
            [(image1, stable, cam1), (image2, stable * 0, cam2)], 1, np.array([[-0.25, -0.25], [0.25, 0.25]])
        )
        is None
    )


def test_workspace_surface_requires_metric_support_and_two_consistent_views(tmp_path):
    xy = np.stack(np.meshgrid(np.linspace(-0.18, 0.18, 6), np.linspace(-0.18, 0.18, 6)), axis=-1).reshape(
        -1, 2
    )
    points = np.column_stack((xy, np.ones(len(xy))))
    calibration = np.array([[160.0, 0, 60, 0], [0, 160.0, 60, 0], [0, 0, 1, 0]])
    image = np.full((120, 120, 3), 100, "uint8")
    stable = np.ones((120, 120), "uint8")
    bounds = np.array([[1.5, 1.5], [2.0, 2.0]])
    (tmp_path / "assets").mkdir()
    view = (image, stable, calibration)
    assert (
        workspace.surface_mesh([view, (image + 120, stable, calibration)], points, 0.0, bounds, tmp_path) == 0
    )
    assert not (tmp_path / "assets/workspace.obj").exists()
    assert workspace.surface_mesh([view, view], points, 0.0, bounds, tmp_path) > 0
    (tmp_path / "scene.xml").write_text(
        '<mujoco><asset><mesh name="workspace" file="assets/workspace.obj" inertia="shell"/></asset><worldbody><geom type="mesh" mesh="workspace"/></worldbody></mujoco>'
    )
    assert mujoco.MjModel.from_xml_path(str(tmp_path / "scene.xml")).nmesh == 1


@pytest.mark.parametrize("calibrate", [False, True])
def test_end_to_end_preserves_collisions_and_abstains_on_blank_stereo(tmp_path, calibrate):
    observations, baseline = setup_scene(tmp_path)
    stamps = [0.0, 0.1, 0.2, 0.3, 0.4]
    calibration = {}
    photo = np.full((96, 128, 3), (78, 92, 119), dtype="uint8")
    for name, offset in (("ext1", 0.0), ("ext2", 0.1)):
        pose = np.eye(4)
        pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
        pose[:3, 3] = [offset, 0.0, 1.0]
        calibration[name] = {
            "fx": 95.0,
            "fy": 95.0,
            "cx": 63.5,
            "cy": 47.5,
            "width": 128,
            "height": 96,
            "pose_camera_to_base": pose.tolist(),
        }
        writer = cv2.VideoWriter(
            str(observations / (name + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 10, (128, 96)
        )
        assert writer.isOpened()
        for _ in stamps:
            writer.write(photo)
        writer.release()
    (observations / "timestamps.json").write_text(json.dumps({"ext1": stamps, "ext2": stamps}))
    (observations / "cameras.json").write_text(json.dumps(calibration))
    result = tmp_path / "result"
    evidence = workspace.reconstruct(observations, baseline, result, calibrate_materials=calibrate)
    assert evidence["triangles"] == evidence["landmarks"] == 0
    assert evidence["table_texture_updated"]
    if calibrate:
        assert evidence["materials"]["table"]["index"] in (0, 1)
        assert ET.parse(result / "scene.xml").find(".//camera") is None
    a = mujoco.MjModel.from_xml_path(str(baseline / "scene.xml"))
    b = mujoco.MjModel.from_xml_path(str(result / "scene.xml"))
    np.testing.assert_array_equal(a.body_mass, b.body_mass)
    np.testing.assert_array_equal(a.geom_size, b.geom_size)
    assert (baseline / "objects.json").read_bytes() == (result / "objects.json").read_bytes()
    if not calibrate:
        assert (baseline / "assets/table.png").read_bytes() != (result / "assets/table.png").read_bytes()
    with pytest.raises(FileExistsError):
        workspace.reconstruct(observations, baseline, result)


def test_timestamp_failure_keeps_baseline_and_destination_clean(tmp_path):
    observations, baseline = setup_scene(tmp_path)
    (observations / "timestamps.json").write_text('{"ext1":[0,1],"ext2":[2,3]}')
    (observations / "cameras.json").write_text("{}")
    with pytest.raises(ValueError, match="common time"):
        workspace.reconstruct(observations, baseline, tmp_path / "result")
    assert not (tmp_path / "result").exists()
    assert ET.parse(baseline / "scene.xml").find("worldbody/body/geom").get("name") == "support"
    with pytest.raises(ValueError, match="outside"):
        workspace.reconstruct(observations, baseline, baseline / "nested")


def test_material_fit_requires_both_cameras_to_support_the_change():
    from openbeam_v2e.reconstruct.demo_materials import admitted, gain_estimate

    rgb = np.full((80, 3), 100.0)
    consistent = [(rgb, rgb * 1.8), (rgb, rgb * 1.75)]
    assert np.all((gain_estimate(consistent) > 1.6) & (gain_estimate(consistent) < 1.8))
    assert gain_estimate([consistent[0], (rgb, rgb * 0.40)]) is None
    assert not admitted(np.array([20.0, 20.0]), np.array([10.0, 21.0]))
    assert admitted(np.array([20.0, 20.0]), np.array([14.0, 19.0]))
