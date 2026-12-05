# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import numpy as np
import pytest

from openbeam_v2e.reconstruct import demo_surface_appearance as support

pytest.importorskip("cv2")
mujoco = pytest.importorskip("mujoco")


def files(folder):
    return {
        p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()
    }


def scene(folder, moving_support=False):
    folder.mkdir()
    moving = "<freejoint/>" if moving_support else ""
    (folder / "scene.xml").write_text(f"""<mujoco>
    <worldbody>
      <body name="target" pos="0 0 -.06"><geom name="support" type="box" size=".64 .49 .06"
       rgba=".12 .10 .10 1" friction=".78 .004 .001"/>{moving}</body>
      <body name="object" pos=".16 -.04 .054"><freejoint/><geom name="moved_block"
       type="box" size=".055 .055 .055" mass=".12"/></body>
    </worldbody></mujoco>""")
    (folder / "objects.json").write_text(
        '{"objects":[{"id":"target"},{"id":"object"}]}'
    )


def views(folder):
    items = []
    for i, position in enumerate(([0.42, -0.82, 0.89], [-0.42, -0.79, 0.91])):
        center = np.asarray(position)
        forward = -center / np.linalg.norm(center)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :3] = np.stack((right, np.cross(forward, right), forward), axis=1)
        pose[:3, 3] = center
        image = np.zeros((160, 224, 3), dtype=np.uint8)
        k = np.array([[170, 0, 110.3], [0, 172, 79.2], [0, 0, 1.0]])
        items.append(
            support.ExteriorView(
                "ext" + str(i + 1),
                pose,
                k,
                image,
                image.copy(),
                np.ones(image.shape[:2], bool),
                list(range(9)),
                image.copy(),
                np.ones(image.shape[:2], bool),
            )
        )
    model, _, frames = support._render(folder, items)
    for item, (original, ids) in zip(items, frames):
        item.fit[:] = original
        item.fit[ids == model.geom("support").id] = (79, 132, 183)
        item.held[:] = item.fit
        item.confirmation[:] = item.fit
    return items


def test_measured_color_improves_both_views_without_changing_contacts(
    tmp_path, monkeypatch
):
    baseline, output = tmp_path / "base", tmp_path / "result"
    scene(baseline)
    photos = views(baseline)
    monkeypatch.setattr(support, "exterior_views", lambda _: photos)
    evidence = support.project_support(tmp_path / "input", baseline, output)
    assert evidence["status"] == "revised"
    assert all(
        m["coverage"] > 0.14 and m["mean_abs_rgb_improvement"] > 35
        for m in evidence["checks"].values()
    )
    assert (
        files(baseline)[Path("objects.json")] == (output / "objects.json").read_bytes()
    )

    original = mujoco.MjModel.from_xml_path(str(baseline / "scene.xml"))
    updated = mujoco.MjModel.from_xml_path(str(output / "scene.xml"))
    skin = updated.geom("observed_support_skin")
    assert (skin.contype[0], skin.conaffinity[0], skin.bodyid[0]) == (0, 0, 0)
    np.testing.assert_array_equal(original.body_mass, updated.body_mass)
    old, new = mujoco.MjData(original), mujoco.MjData(updated)
    for _ in range(150):
        mujoco.mj_step(original, old)
        mujoco.mj_step(updated, new)
    np.testing.assert_allclose(new.qpos, old.qpos, atol=1e-12, rtol=0)
    assert new.ncon == old.ncon > 0


@pytest.mark.parametrize("conflict", ["cross_view", "held", "confirmation"])
def test_conflicting_evidence_keeps_all_original_bytes(tmp_path, monkeypatch, conflict):
    baseline, output = tmp_path / "base", tmp_path / "result"
    scene(baseline)
    photos = views(baseline)
    if conflict == "cross_view":
        photos[1].fit[:] = [255, 0, 0]
    else:
        _, _, originals = support._render(baseline, photos)
        for view, (image, _) in zip(photos, originals):
            if conflict == "held":
                view.held[:] = image
            else:
                view.confirmation[:] = image
    monkeypatch.setattr(support, "exterior_views", lambda _: photos)
    result = support.project_support(tmp_path / "input", baseline, output)
    assert result["status"] == "unchanged"
    assert files(output) == files(baseline)


def test_movable_support_and_partial_output(tmp_path, monkeypatch):
    base, result = tmp_path / "base", tmp_path / "result"
    scene(base, moving_support=True)
    obs = views(base)
    monkeypatch.setattr(support, "exterior_views", lambda _: obs)
    with pytest.raises(ValueError, match="fixed to the world"):
        support.project_support(tmp_path / "input", base, result)
    assert not result.exists()


def test_overlapping_source_times_abstain_without_copying_image_data(tmp_path):
    (tmp_path / "timestamps.json").write_text(
        json.dumps({"ext1": [0, 1], "ext2": [0, 1]})
    )
    (tmp_path / "cameras.json").write_text(json.dumps({"ext1": {}, "ext2": {}}))
    assert support.exterior_views(tmp_path) == []
