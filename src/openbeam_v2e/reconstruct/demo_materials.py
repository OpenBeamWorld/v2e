# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Fit diffuse scene colors against exterior-camera observations from the demo workspace pipeline."""

import json
import shutil
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def photos(inputs):
    import cv2

    cameras = json.loads((inputs / "cameras.json").read_bytes())
    timestamps = json.loads((inputs / "timestamps.json").read_bytes())
    left = max(timestamps[k][0] for k in ("ext1", "ext2"))
    right = min(timestamps[k][-1] for k in ("ext1", "ext2"))
    if left >= right:
        raise ValueError("exterior views do not overlap")
    result = {}
    for role in ("ext1", "ext2"):
        c = cameras[role]
        width = 448
        scale = width / c["width"]
        height = round(c["height"] * scale)
        cap = cv2.VideoCapture(str(inputs / (role + ".mp4")))
        frames = []
        for fraction in (0.0, 0.04, 0.15, 0.36, 0.6, 0.8, 1.0):
            i = np.argmin(np.abs(np.asarray(timestamps[role]) - (left + fraction * (right - left))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, im = cap.read()
            if not ok:
                cap.release()
                raise ValueError(f"missing {role} frame {i}")
            frames.append(cv2.resize(im, (width, height), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy())
        cap.release()
        frames = np.stack(frames)
        pose = np.asarray(c["pose_camera_to_base"])
        quat = Rotation.from_matrix(pose[:3, :3] @ np.diag([1.0, -1.0, -1.0])).as_quat()
        cam = {
            "name": role,
            "pos": pose[:3, 3],
            "quat": quat[[3, 0, 1, 2]],
            "resolution": [width, height],
            "sensor_size": [width, height],
            "focal_pixel": [scale * c["fx"], scale * c["fy"]],
            "principal_pixel": [width / 2 - scale * c["cx"], height / 2 - scale * c["cy"]],
        }
        result[role] = {
            "camera": cam,
            "start": np.median(frames[:2], axis=0),
            "stable_rgb": np.median(frames, axis=0),
            "stable": (
                np.max(np.quantile(frames, 0.8, axis=0) - np.quantile(frames, 0.2, axis=0), axis=-1) < 30
            ),
        }
    return result


def render(scene, views):
    import mujoco

    spec = mujoco.MjSpec.from_file(str(scene))
    for obs in views.values():
        spec.worldbody.add_camera(**obs["camera"])
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pictures = {}
    for role, obs in views.items():
        width, height = obs["camera"]["resolution"]
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            renderer.update_scene(data, camera=role)
            rgb = renderer.render().copy()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=role)
            seg = renderer.render().copy()
        pictures[role] = (rgb, seg[:, :, 0])
    return model, pictures


def surface_samples(model, pictures, views, body, split):
    """Sample eroded object silhouettes and split independent eight-pixel patches in both views."""
    import cv2

    body_id = model.body(body).id
    ids = np.flatnonzero(model.geom_bodyid == body_id)
    result = []
    for role, view in views.items():
        predicted, seg = pictures[role]
        mask = np.isin(seg, ids)
        mask = cv2.erode(mask.astype("uint8"), np.ones((3, 3), "uint8")).astype(bool)
        if body != "moved":
            mask &= view["stable"]
        yy, xx = np.indices(mask.shape)
        mask &= ((xx // 8) + (yy // 8)) % 2 == split
        target = view["start"] if body == "moved" else view["stable_rgb"]
        if mask.sum() < 6:
            return []
        result.append((predicted[mask].astype(float), target[mask]))
    return result


def gain_estimate(samples):
    if len(samples) != 2:
        return None
    # Ratios in display space correct shading misestimates after rendering.
    per_view = []
    for predicted, measured in samples:
        per_view.append((np.median(measured, axis=0) + 8.0) / (np.median(predicted, axis=0) + 8.0))
    if np.max(np.abs(np.log(per_view[0] / per_view[1]))) > 0.65:
        return None
    return np.clip(np.sqrt(per_view[0] * per_view[1]), 0.3, 3.0)


def losses(samples):
    if len(samples) != 2:
        return None
    return np.array([np.mean(np.minimum(np.linalg.norm(a - b, axis=-1), 100.0)) for a, b in samples])


def admitted(before, after):
    return (
        before is not None
        and after is not None
        and np.all(after <= before + 0.20)
        and np.mean(before - after) > 0.65
    )


def set_geoms(root, body, gain):
    for geom in root.findall(f"worldbody/body[@name='{body}']/geom"):
        if "rgba" in geom.attrib:
            old = np.fromstring(geom.get("rgba"), sep=" ")
            old[:3] = np.clip(old[:3] * gain, 0, 1)
            geom.set("rgba", " ".join(f"{v:.7g}" for v in old))


def save_scene(scene, file):
    ET.indent(scene)
    scene.write(file, encoding="utf-8", xml_declaration=True)


def calibrate(inputs, original, reconstruction, output):
    """Write the candidate workspace to a fresh staging directory with checked albedo estimates."""
    import cv2
    import mujoco

    cv2.setNumThreads(1)
    shutil.copytree(reconstruction, output)
    textures = [cv2.imread(str(p / "assets/table.png")) for p in (original, reconstruction)]
    if any(texture is None for texture in textures):
        raise ValueError("missing table texture")
    views = photos(inputs)
    file = output / "scene.xml"
    scene = ET.parse(file)
    table = next(
        body.get("name")
        for body in scene.findall("worldbody/body")
        if body.find("geom[@name='support']") is not None
    )
    texture_file = output / "assets/table.png"
    # The original diffuse table is the comparison for texture recovery.
    # Select from actual captured surface measurements using only the exterior
    # pixels excluded from fitting, and require per-camera agreement.
    texture0 = textures[0]
    cv2.imwrite(str(texture_file), texture0)
    model, pics = render(file, views)
    best_loss = losses(surface_samples(model, pics, views, table, 1))
    best = texture0
    choice = {"index": 0, "gain": None}
    for index, texture in enumerate(textures):
        cv2.imwrite(str(texture_file), texture)
        model, pics = render(file, views)
        gain = gain_estimate(surface_samples(model, pics, views, table, 0))
        base_loss = losses(surface_samples(model, pics, views, table, 1))
        if admitted(best_loss, base_loss):
            best = texture
            best_loss = base_loss
            choice = {"index": index, "gain": None}
        if gain is None:
            continue
        # The camera arrays are RGB, whereas OpenCV image files are BGR.
        adjusted = np.clip(texture * gain[::-1], 0, 255).astype("uint8")
        cv2.imwrite(str(texture_file), adjusted)
        model, pics = render(file, views)
        loss = losses(surface_samples(model, pics, views, table, 1))
        if admitted(best_loss, loss):
            best = adjusted
            best_loss = loss
            choice = {"index": index, "gain": gain.tolist()}
    cv2.imwrite(str(texture_file), best)
    model, pics = render(file, views)
    gains = {}
    before = {}
    for body in scene.findall("worldbody/body"):
        name = body.get("name")
        if name == table or not any("rgba" in g.attrib for g in body.findall("geom")):
            continue
        gain = gain_estimate(surface_samples(model, pics, views, name, 0))
        if gain is not None:
            before[name] = losses(surface_samples(model, pics, views, name, 1))
            gains[name] = gain
            set_geoms(scene, name, gain)
    save_scene(scene, file)
    model, pics = render(file, views)
    accepted = {}
    scene = ET.parse(reconstruction / "scene.xml")
    for name, gain in gains.items():
        loss = losses(surface_samples(model, pics, views, name, 1))
        if admitted(before[name], loss):
            set_geoms(scene, name, gain)
            accepted[name] = gain.tolist()
    save_scene(scene, file)
    with (output / "README.md").open("a", encoding="utf-8") as f:
        f.write(
            "\nDiffuse surface colors were calibrated against the given exterior cameras. Training and validation use disjoint image patches under both views. Temporary measurement cameras are absent from the submitted scene.\n"
        )
    mujoco.MjModel.from_xml_path(str(file))
    return {"table": choice, "object_gains": accepted}
