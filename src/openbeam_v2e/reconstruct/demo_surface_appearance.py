# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Project calibrated video colors onto the top of an existing physical box support."""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class ExteriorView:
    role: str
    pose: np.ndarray
    intrinsics: np.ndarray
    fit: np.ndarray
    held: np.ndarray
    stable: np.ndarray
    frames: list[int]
    confirmation: np.ndarray
    confirmation_stable: np.ndarray

    @property
    def projection(self):
        return self.intrinsics @ np.linalg.inv(self.pose)[:3]


def exterior_views(folder):
    """Decode nonoverlapping fit and confirmation times on the cameras' common clock."""
    import cv2

    calibration = json.loads((folder / "cameras.json").read_bytes())
    times = json.loads((folder / "timestamps.json").read_bytes())
    roles = ("ext1", "ext2")
    for role in roles:
        sequence = np.asarray(times[role], dtype=float)
        if (
            sequence.ndim != 1
            or not len(sequence)
            or not np.isfinite(sequence).all()
            or np.any(np.diff(sequence) < 0)
        ):
            raise ValueError(f"invalid timestamps for {role}")
    start = max(times[r][0] for r in roles)
    end = min(times[r][-1] for r in roles)
    if end <= start:
        return []
    views = []
    for role in roles:
        camera = calibration[role]
        indices = [
            int(np.argmin(abs(np.asarray(times[role]) - (start + f * (end - start)))))
            for f in (0.05, 0.43, 0.85, 0.16, 0.60, 0.96, 0.26, 0.53, 0.72)
        ]
        if len(set(indices)) != len(indices):
            return []
        width = 320
        scale = width / camera["width"]
        height = round(camera["height"] * scale)
        k = np.array(
            [
                [scale * camera["fx"], 0, scale * camera["cx"]],
                [0, scale * camera["fy"], scale * camera["cy"]],
                [0, 0, 1.0],
            ]
        )
        pose = np.asarray(camera["pose_camera_to_base"], dtype=float)
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-5)
        ):
            raise ValueError(
                f"invalid pinhole camera or camera-to-base pose for {role}"
            )
        cap = cv2.VideoCapture(str(folder / f"{role}.mp4"))
        images = []
        try:
            for index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"missing frame {index} from {role}")
                images.append(
                    cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                )
        finally:
            cap.release()
        images = np.stack(images)
        fit = np.median(images[:3], axis=0).astype("uint8")
        held = np.median(images[3:6], axis=0).astype("uint8")
        stable = (
            (np.ptp(images[:3], axis=0).max(axis=2) < 27)
            & (np.ptp(images[3:6], axis=0).max(axis=2) < 27)
            & (np.abs(fit.astype(float) - held).max(axis=2) < 24)
        )
        stable = cv2.erode(stable.astype("uint8"), np.ones((3, 3), "uint8")) > 0
        # These three frames never enter the spatial mask, mesh, RGB texture or gain fit.
        confirmation = np.median(images[6:], axis=0).astype("uint8")
        still = (np.ptp(images[6:], axis=0).max(axis=2) < 27).astype("uint8")
        still = cv2.erode(still, np.ones((3, 3), "uint8")) > 0
        views.append(
            ExteriorView(role, pose, k, fit, held, stable, indices, confirmation, still)
        )
    if np.linalg.norm(views[0].pose[:3, 3] - views[1].pose[:3, 3]) < 0.05:
        return []
    return views


def _render(folder, views):
    import mujoco

    from .demo_materials import render

    cameras = {}
    for view in views:
        height, width = view.fit.shape[:2]
        k = view.intrinsics
        name = "source_" + view.role
        rotation = view.pose[:3, :3] @ np.diag([1, -1, -1])
        cameras[name] = {
            "camera": {
                "name": name,
                "pos": view.pose[:3, 3],
                "quat": np.roll(Rotation.from_matrix(rotation).as_quat(), 1),
                "resolution": [width, height],
                "sensor_size": [width, height],
                "focal_pixel": [k[0, 0], k[1, 1]],
                "principal_pixel": [width / 2 - k[0, 2], height / 2 - k[1, 2]],
            }
        }
    model, pictures = render(folder / "scene.xml", cameras)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, [(rgb[:, :, ::-1], ids) for rgb, ids in pictures.values()]


def _measure(model, data, views, frames):
    import cv2
    import mujoco

    support = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "support")
    if support < 0 or model.geom_type[support] != mujoco.mjtGeom.mjGEOM_BOX:
        raise ValueError("expected a physical box geom named support")
    body = model.geom_bodyid[support]
    if not (model.geom_contype[support] or model.geom_conaffinity[support]):
        raise ValueError("support must have physical collision geometry")
    if model.body_weldid[body] != 0:
        raise ValueError("support must be fixed to the world")
    hx, hy, hz = model.geom_size[support]
    width, height = np.clip(
        np.ceil(2 * np.array([hx, hy]) / 0.0038).astype(int), 20, 330
    )
    x, y = np.meshgrid(np.linspace(-hx, hx, width), np.linspace(-hy, hy, height))
    rotation = data.geom_xmat[support].reshape(3, 3)
    grid = (
        np.stack((x, y, np.full_like(x, hz + 0.00035)), axis=-1) @ rotation.T
        + data.geom_xpos[support]
    )
    known = np.ones((height, width), dtype=bool)
    colors = []
    for view, (_, ids) in zip(views, frames):
        p = view.projection
        projected = grid @ p[:, :3].T + p[:, 3]
        depth = projected[:, :, 2]
        uv = (projected[:, :, :2] / np.maximum(depth[:, :, None], 0.0001)).astype(
            "float32"
        )

        def sample(image, uv=uv):
            return cv2.remap(image.astype("float32"), uv, None, cv2.INTER_LINEAR)

        h, w = view.fit.shape[:2]
        known &= (
            (depth > 0.12)
            & (uv[:, :, 0] >= 2)
            & (uv[:, :, 1] >= 2)
            & (uv[:, :, 0] < w - 2)
            & (uv[:, :, 1] < h - 2)
            & (sample(view.stable) > 0.95)
            & (sample(ids == support) > 0.95)
        )
        colors.append(sample(view.fit))
    difference = np.abs(colors[0] - colors[1])
    known &= (difference.mean(axis=2) < 24) & (difference.max(axis=2) < 60)
    known = cv2.medianBlur(known.astype("uint8"), 3)
    texture = np.clip((colors[0] + colors[1]) * 0.5, 0, 255).astype("uint8")
    texture[cv2.dilate(known, np.ones((5, 5), "uint8")) == 0] = 0

    step = 3
    vertices = grid[::step, ::step].reshape(-1, 3)
    rows, cols = np.indices(grid[::step, ::step].shape[:2])
    uv = np.column_stack(
        ((cols.ravel() * step + 0.5) / width, 1 - (rows.ravel() * step + 0.5) / height)
    )
    visible = cv2.erode(known, np.ones((3, 3), "uint8"))[::step, ::step].ravel()
    indices = np.arange(len(vertices)).reshape(rows.shape)
    a, b = indices[:-1, :-1].ravel(), indices[:-1, 1:].ravel()
    c, d = indices[1:, :-1].ravel(), indices[1:, 1:].ravel()
    faces = np.vstack((np.column_stack((a, b, c)), np.column_stack((b, d, c))))
    faces = faces[visible[faces].all(axis=1)]
    if len(faces) < 4:
        return None
    used, compact = np.unique(faces, return_inverse=True)
    faces = compact.reshape(-1, 3)
    top = vertices[used]
    # The second side lies inside the original support. It gives MuJoCo a
    # three-dimensional shell while the original box continues to carry load.
    verts = np.vstack((top, top - 0.0007 * rotation[:, 2]))
    uv = np.tile(uv[used], (2, 1))
    triangles = np.vstack((faces, faces[:, ::-1] + len(top)))
    return verts, uv, triangles, texture


def _install(folder, geometry):
    import cv2

    vertices, uv, faces, texture = geometry
    assets = folder / "assets"
    assets.mkdir(exist_ok=True)
    path = assets / "observed_table_skin.png"
    mesh = assets / "observed_table_skin.obj"
    if path.exists() or mesh.exists():
        raise ValueError("the baseline already contains measured support assets")
    with mesh.open("w", encoding="ascii") as stream:
        for v in vertices:
            stream.write("v " + " ".join(format(x, ".8g") for x in v) + "\n")
        for point in uv:
            stream.write("vt " + " ".join(format(x, ".8g") for x in point) + "\n")
        for face in faces + 1:
            stream.write("f " + " ".join(f"{i}/{i}" for i in face) + "\n")
    if not cv2.imwrite(str(path), texture):
        raise OSError(f"failed to write {path}")
    tree = ET.parse(folder / "scene.xml")
    root = tree.getroot()
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="observed_support_rgb",
        type="2d",
        file="assets/observed_table_skin.png",
    )
    ET.SubElement(
        asset,
        "material",
        name="observed_support_rgb",
        texture="observed_support_rgb",
        specular="0",
        shininess="0",
        reflectance="0",
        emission=".32",
    )
    ET.SubElement(
        asset,
        "mesh",
        name="observed_support_skin",
        file="assets/observed_table_skin.obj",
        inertia="shell",
    )
    ET.SubElement(
        root.find("worldbody"),
        "geom",
        name="observed_support_skin",
        type="mesh",
        mesh="observed_support_skin",
        material="observed_support_rgb",
        contype="0",
        conaffinity="0",
        mass="0",
    )
    tree.write(folder / "scene.xml", encoding="utf-8", xml_declaration=True)
    return path


def _fit_and_verify(baseline, candidate, views):
    import cv2

    model, data, original = _render(baseline, views)
    surface = _measure(model, data, views, original)
    if surface is None:
        return {"status": "unchanged", "reason": "insufficient two-camera support"}
    texture = _install(candidate, surface)
    fitted_model, _, fitted = _render(candidate, views)
    support = fitted_model.geom("observed_support_skin").id
    ratios = []
    for view, (image, ids) in zip(views, fitted):
        mask = (ids == support) & view.stable & (image.min(axis=2) > 8)
        if mask.any():
            ratios.append(
                np.median(
                    (view.fit[mask].astype(float) + 2)
                    / (image[mask].astype(float) + 2),
                    axis=0,
                )
            )
    gain = np.clip(np.median(ratios, axis=0), 0.65, 1.55) if ratios else np.ones(3)
    if not cv2.imwrite(
        str(texture), np.clip(surface[3] * gain, 0, 255).astype("uint8")
    ):
        raise OSError(f"failed to write {texture}")

    final_model, _, rendered = _render(candidate, views)
    support = final_model.geom("observed_support_skin").id
    if (model.nq, model.nv, model.nbody, model.ngeom + 1) != (
        final_model.nq,
        final_model.nv,
        final_model.nbody,
        final_model.ngeom,
    ):
        raise ValueError("visual support changed the compiled physical topology")
    for key in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
        if not np.array_equal(getattr(model, key), getattr(final_model, key)):
            raise ValueError(f"visual support changed {key}")
    checks = {}
    independent = {}
    for view, (old, _), (new, ids) in zip(views, original, rendered):
        for output, observed, stable in (
            (checks, view.held, view.stable),
            (independent, view.confirmation, view.confirmation_stable),
        ):
            mask = (ids == support) & stable
            target = observed.astype(float)
            change = (np.abs(old - target) - np.abs(new - target)).mean(axis=2)
            output[view.role] = {
                "coverage": float(mask.mean()),
                "mean_abs_rgb_improvement": float(change[mask].mean())
                if mask.any()
                else 0.0,
                "full_abs_rgb_improvement": float(change[stable].mean())
                if stable.any()
                else 0.0,
            }
    accepted = all(
        c["coverage"] >= 0.03
        and c["mean_abs_rgb_improvement"] >= 3
        and c["full_abs_rgb_improvement"] >= -1e-6
        for c in (*checks.values(), *independent.values())
    )
    return {
        "status": "revised" if accepted else "unchanged",
        "checks": checks,
        "independent_checks": independent,
        "fit_gain_bgr": gain.tolist(),
        "source_triangles": len(surface[2]) // 2,
        "frames": {v.role: v.frames for v in views},
    }


def project_support(inputs: Path, baseline: Path, output: Path) -> dict:
    """Write a new package, retaining the original bytes on an inconclusive held-view test."""
    inputs, baseline, output = (Path(p).resolve() for p in (inputs, baseline, output))
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(inputs) or output.is_relative_to(baseline):
        raise ValueError(
            "output must be outside the observation and baseline directories"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    views = exterior_views(inputs)
    with TemporaryDirectory(prefix=".support-appearance-", dir=output.parent) as work:
        candidate = Path(work) / "candidate"
        shutil.copytree(baseline, candidate)
        result = (
            _fit_and_verify(baseline, candidate, views)
            if views
            else {
                "status": "unchanged",
                "reason": "insufficient disjoint calibrated observations",
            }
        )
        if result["status"] == "unchanged":
            candidate = Path(work) / "unchanged"
            shutil.copytree(baseline, candidate)
        candidate.rename(output)
    return result
