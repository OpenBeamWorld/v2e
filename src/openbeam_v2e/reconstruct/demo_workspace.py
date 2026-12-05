# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Reconstruct static workspace surfaces from the two calibrated exterior videos.

The existing moving and receiving bodies are supplied by the original video
reconstruction. This pass uses only agent inputs and that existing submission.

Install the `demo-workspace` extra and run:

    python -m openbeam_v2e.reconstruct.demo_workspace INPUT BASELINE OUTPUT

Use `--calibrate-materials` to fit the diffuse surface colors against disjoint
pixel samples from both exterior videos.
Use `--fit-colored-blocks` to fit the dimensions and pose of named chromatic
cubes or blocks when both calibrated silhouettes and a passive gravity check agree.
Use `--measure-pickup-motion` to report surface features that start at rest
and rise together in both camera views. The calibrated patch location is
returned as diagnostic evidence.

INPUT is a RoboSimReady demo input directory. BASELINE is a self-contained
MuJoCo submission with an axis-aligned box geom named `support` and tabletop
texture at assets/table.png. OUTPUT must be a new sibling or separate folder.
The original collision shapes, including those of the moving body, are retained.
"""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree


def read_views(folder):
    import cv2

    calibration = json.loads((folder / "cameras.json").read_bytes())
    timestamps = json.loads((folder / "timestamps.json").read_bytes())
    for name in ("ext1", "ext2"):
        t = np.asarray(timestamps[name], dtype=float)
        if t.ndim != 1 or len(t) < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) < 0):
            raise ValueError(f"invalid timestamps for {name}")
    start = max(timestamps[v][0] for v in ("ext1", "ext2"))
    stop = min(timestamps[v][-1] for v in ("ext1", "ext2"))
    if stop <= start:
        raise ValueError("the two exterior views have no common time interval")
    views = []
    for name in ("ext1", "ext2"):
        cam = calibration[name]
        cap = cv2.VideoCapture(str(folder / (name + ".mp4")))
        frames = []
        width = 640
        scale = width / cam["width"]
        height = round(cam["height"] * scale)
        for time in np.linspace(start, stop, 11):
            index = np.argmin(np.abs(np.array(timestamps[name]) - time))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                cap.release()
                raise ValueError(f"missing video frame {name} {index}")
            frames.append(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA))
        cap.release()
        photos = np.stack(frames).astype("float32")
        median = np.median(photos, axis=0).astype("uint8")
        variation = np.max(np.quantile(photos, 0.90, axis=0) - np.quantile(photos, 0.10, axis=0), axis=2)
        # Reject the robot's swept pixels and locations where an object changed.
        stable = cv2.erode((variation < 26).astype("uint8"), np.ones((5, 5), "uint8"))
        k = np.array(
            [
                [cam["fx"] * scale, 0.0, cam["cx"] * scale],
                [0.0, cam["fy"] * scale, cam["cy"] * scale],
                [0.0, 0.0, 1.0],
            ]
        )
        projection = k @ np.linalg.inv(cam["pose_camera_to_base"])[:3]
        views.append((median, stable, projection))
    return views


def project(points, projection):
    homogeneous = points @ projection[:, :3].T + projection[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        return homogeneous[:, :2] / homogeneous[:, 2:], homogeneous[:, 2]


def sample(image, uv):
    import cv2

    shape = uv.shape[:-1]
    # remap uses signed 16-bit indexing for dimensions; use tiles for a long query.
    blocks = np.array_split(uv.reshape(-1, 2).astype("float32"), max(1, (uv.size // 2 + 7999) // 8000))
    return np.concatenate(
        [cv2.remap(image, b[:, None], None, cv2.INTER_LINEAR).reshape(len(b), -1) for b in blocks]
    ).reshape(*shape, -1)


def landmarks(views):
    import cv2

    detector = cv2.AffineFeature_create(cv2.SIFT_create(nfeatures=1300, contrastThreshold=0.02), 3)
    features = [
        detector.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), stable * 255)
        for im, stable, _ in views
    ]
    if any(d is None or len(d) < 3 for _, d in features):
        return np.empty((0, 3))
    good = []
    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 72})
    for a, b in ((0, 1), (1, 0)):
        p0, p1 = views[a][2], views[b][2]
        c0 = np.linalg.svd(p0)[2][-1]
        e = p1 @ c0
        ex = np.array([[0.0, -e[2], e[1]], [e[2], 0.0, -e[0]], [-e[1], e[0], 0.0]])
        f = ex @ p1 @ np.linalg.pinv(p0)
        xy0 = np.array([k.pt for k in features[a][0]])
        xy1 = np.array([k.pt for k in features[b][0]])
        pairs = matcher.knnMatch(features[a][1], features[b][1], k=min(12, len(xy1)))
        best = {}
        for group in pairs:
            if not group:
                continue
            idx = group[0].queryIdx
            line = f @ np.r_[xy0[idx], 1.0]
            line /= max(np.linalg.norm(line[:2]), 1e-12)
            matches = [m for m in group if abs(xy1[m.trainIdx] @ line[:2] + line[2]) < 3.2]
            if not matches:
                continue
            first = matches[0]
            distinct = next(
                (m for m in matches[1:] if np.linalg.norm(xy1[m.trainIdx] - xy1[first.trainIdx]) > 6), None
            )
            if first.distance < 235 and (distinct is None or first.distance < 0.79 * distinct.distance):
                best[idx] = first.trainIdx
        good.append(best)
    ids = [
        (i, j)
        for i, j in good[0].items()
        if j in good[1]
        and np.linalg.norm(np.subtract(features[0][0][good[1][j]].pt, features[0][0][i].pt)) < 3
    ]
    if len(ids) < 4:
        return np.empty((0, 3))
    pixels = [np.array([features[v][0][pair[v]].pt for pair in ids]) for v in (0, 1)]
    xyz = cv2.triangulatePoints(views[0][2], views[1][2], pixels[0].T, pixels[1].T).T
    xyz = xyz[:, :3] / xyz[:, 3:]
    keep = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) < 5.0)
    for requested, (_, _, p) in zip(pixels, views):
        uv, depth = project(xyz, p)
        keep &= (depth > 0.10) & (np.linalg.norm(uv - requested, axis=1) < 2.8)
    points = xyz[keep]
    if not len(points):
        return points
    return points[np.unique(np.round(points / 0.007), axis=0, return_index=True)[1]]


def fitted_planes(points):
    # Each fitted plane has independent metric stereo support. It can only
    # contribute textured faces inside that support's triangulated boundary.
    remaining = points.copy()
    rng = np.random.default_rng(14567)
    groups = []
    for _ in range(12):
        if len(remaining) < 8:
            break
        triples = remaining[rng.integers(len(remaining), size=(700, 3))]
        normal = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
        length = np.linalg.norm(normal, axis=1)
        normal /= np.maximum(length[:, None], 1e-9)
        distances = np.abs(remaining @ normal.T - np.sum(triples[:, 0] * normal, axis=1))
        distances[:, length < 0.004] = np.inf
        index = np.argmax((distances < 0.017).sum(axis=0))
        inlier = distances[:, index] < 0.017
        if inlier.sum() < 8:
            break
        p = remaining[inlier]
        center = np.median(p, axis=0)
        _, axes, basis = np.linalg.svd((p - center), full_matrices=False)
        coords = (p - center) @ basis[:2].T
        if axes[1] > 0.07:
            groups.append((center, basis, coords))
        remaining = remaining[~inlier]
    return groups


def observed_faces(points, table_z, bounds):
    """Bound the support of each plane by its measured metric landmarks."""
    for center, basis, coords in fitted_planes(points):
        try:
            faces = Delaunay(coords).simplices
        except QhullError:
            continue
        xyz = center + coords @ basis[:2]
        for face in faces:
            tri = xyz[face]
            edges = np.linalg.norm(tri - np.roll(tri, 1, axis=0), axis=1)
            if edges.max() <= 0.90 and edges.min() >= 0.012:
                yield tri
    # Recover the visible overhang of the working surface. Only project a
    # small distance beyond the prior extent and retain multiview consensus.
    dx = 0.055
    lo, hi = bounds
    table_points = points[np.abs(points[:, 2] - table_z) < 0.035, :2]
    if len(table_points) < 3:
        return
    measured = cKDTree(table_points)
    for x in np.arange(lo[0] - 0.30, hi[0] + 0.30, dx):
        for y in np.arange(lo[1] - 0.30, hi[1] + 0.30, dx):
            if measured.query([x + dx / 2, y + dx / 2])[0] > 0.23:
                continue
            corners = np.array(
                [[x, y, table_z], [x + dx, y, table_z], [x + dx, y + dx, table_z], [x, y + dx, table_z]]
            )
            if np.any(((corners[:, :2] >= lo) & (corners[:, :2] <= hi)).all(axis=1)):
                continue
            yield corners[[0, 1, 2]]
            yield corners[[0, 2, 3]]


def surface_mesh(views, points, table_z, bounds, output):
    import cv2

    vertices, uvs, triangles = [], [], []
    atlas_tiles = []
    grid = np.stack(np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 12)), axis=-1)
    bary = np.stack([1 - grid[:, :, 0] - grid[:, :, 1], grid[:, :, 0], grid[:, :, 1]], axis=-1)
    interior = bary.min(axis=-1) > 0.09
    for vertices3 in observed_faces(points, table_z, bounds):
        pixels3 = np.einsum("ijk,kl->ijl", bary, vertices3)
        centroid = vertices3.mean(axis=0)
        # The occupied table already carries its own collision and optical
        # geometry. Avoid reintroducing static fragments of a moved object.
        if (
            np.all(centroid[:2] >= bounds[0])
            and np.all(centroid[:2] <= bounds[1])
            and centroid[2] >= table_z - 0.05
            and centroid[2] < table_z + 0.50
        ):
            continue
        colors = []
        for img, stable, p in views:
            uv, depth = project(pixels3.reshape(-1, 3), p)
            uv = uv.reshape(*grid.shape)
            if (depth.reshape(interior.shape)[interior] < 0.1).any() or sample(stable.astype("float32"), uv)[
                :, :, 0
            ][interior].mean() < 0.90:
                break
            colors.append(sample(img, uv).astype("float32"))
        if len(colors) != 2:
            continue
        delta = np.linalg.norm(colors[0] - colors[1], axis=2)
        if np.median(delta[interior]) > 28 or np.quantile(delta[interior], 0.85) > 60:
            continue
        tile = np.clip((colors[0] + colors[1]) * 0.5, 0, 255).astype("uint8")
        atlas_tiles.append(tile)
        first = len(vertices)
        vertices.extend(vertices3)
        triangles.append((first, first + 1, first + 2))
    if len(triangles) < 2:
        return 0
    side = int(np.ceil(np.sqrt(len(triangles))))
    atlas = np.zeros((side * 12, side * 12, 3), "uint8")
    for i, tile in enumerate(atlas_tiles):
        y, x = divmod(i, side)
        atlas[y * 12 : (y + 1) * 12, x * 12 : (x + 1) * 12] = tile
        for dx, dy in ((0.5, 0.5), (11.5, 0.5), (0.5, 11.5)):
            uvs.append(((12 * x + dx) / (side * 12), 1 - (12 * y + dy) / (side * 12)))
    # Physical surfaces have a finite thickness. A 1 mm backing keeps a set
    # of coplanar triangles a valid 3D mesh for MuJoCo's convex-hull loader.
    v = np.asarray(vertices).reshape(-1, 3, 3)
    normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1))[:, None]
    back = (v - 0.001 * normals[:, None, :]).reshape(-1, 3)
    with (output / "assets/workspace.obj").open("w", encoding="ascii") as stream:
        for x, y, z in np.vstack((vertices, back)):
            stream.write(f"v {x:.7f} {y:.7f} {z:.7f}\n")
        for u, v in uvs:
            stream.write(f"vt {u:.7f} {v:.7f}\n")
        for a, b, c in triangles:
            # Provide both sides since exterior cameras can face opposite sides of a partition.
            stream.write(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n")
            offset = len(vertices) + 1
            stream.write(f"f {c + offset}/{c + 1} {b + offset}/{b + 1} {a + offset}/{a + 1}\n")
    cv2.imwrite(str(output / "assets/workspace.png"), atlas)
    return len(triangles)


def table_image(views, z, bounds):
    import cv2

    dimensions = np.maximum(8, np.minimum(550, np.ceil((bounds[1] - bounds[0]) / 0.003).astype(int)))
    x, y = np.meshgrid(
        np.linspace(*bounds[:, 0], dimensions[0]), np.linspace(*bounds[::-1, 1], dimensions[1])
    )
    xyz = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, z)))
    colors, masks = [], []
    for img, stable, p in views:
        uv, depth = project(xyz, p)
        uv = uv.reshape(*x.shape, 2)
        masks.append((sample(stable.astype("float32"), uv)[:, :, 0] > 0.95) & (depth.reshape(x.shape) > 0.10))
        colors.append(sample(img, uv).astype("float32"))
    agree = np.linalg.norm(colors[0] - colors[1], axis=-1) < 45
    known = masks[0] & masks[1] & agree
    if known.sum() < 40:
        return None
    merged = ((colors[0] + colors[1]) * 0.5).astype("uint8")
    # Preserve the observed surface pattern. Fill unsupported locations only
    # from neighbouring confirmed tabletop pixels, rejecting occluding objects.
    missing = (~known).astype("uint8")
    return cv2.inpaint(merged, missing, 4, cv2.INPAINT_TELEA)


def _build(inputs, baseline, output):
    import cv2
    import mujoco

    cv2.setNumThreads(1)
    # FLANN builds randomized search trees. Reset to OpenCV's fresh-process
    # seed so repeated library calls reproduce the standalone CLI.
    cv2.setRNGSeed(0)
    views = read_views(inputs)
    points = landmarks(views)
    shutil.copytree(baseline, output)
    scene = ET.parse(output / "scene.xml")
    root = scene.getroot()
    tables = [
        body for body in root.findall("worldbody/body") if body.find("geom[@name='support']") is not None
    ]
    if len(tables) != 1:
        raise ValueError("expected one top-level table body with a box geom named support")
    table = tables[0]
    support = table.find("geom[@name='support']")
    center = np.fromstring(table.get("pos"), sep=" ")
    half = np.fromstring(support.get("size"), sep=" ")
    if (
        half.shape != (3,)
        or center.shape != (3,)
        or not np.isfinite([center, half]).all()
        or (half <= 0).any()
    ):
        raise ValueError("the support box requires a finite metric position and three positive half-sizes")
    if (
        support.get("type", "sphere") != "box"
        or set(support.attrib).intersection(
            {"quat", "euler", "pos", "axisangle", "xyaxes", "zaxis", "fromto"}
        )
        or set(table.attrib).intersection({"quat", "axisangle", "xyaxes", "zaxis"})
        or np.any(np.fromstring(table.get("euler", "0 0 0"), sep=" "))
    ):
        raise ValueError("this reconstruction expects an axis-aligned, centered table box")
    if not (output / "assets/table.png").is_file():
        raise ValueError("baseline tabletop texture assets/table.png is missing")
    bounds = np.stack([center[:2] - half[:2], center[:2] + half[:2]])
    z = center[2] + half[2]
    texture = table_image(views, z, bounds)
    if texture is not None:
        cv2.imwrite(str(output / "assets/table.png"), texture)
    n = surface_mesh(views, points, z, bounds, output)
    if n:
        asset = root.find("asset")
        ET.SubElement(asset, "texture", name="observed_workspace_rgb", type="2d", file="assets/workspace.png")
        ET.SubElement(
            asset, "material", name="observed_workspace", texture="observed_workspace_rgb", specular=".05"
        )
        ET.SubElement(asset, "mesh", name="measured_workspace", file="assets/workspace.obj", inertia="shell")
        body = ET.SubElement(root.find("worldbody"), "body", name="workspace_surfaces")
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh="measured_workspace",
            material="observed_workspace",
            contype="0",
            conaffinity="0",
            mass="0",
        )
        manifest = json.loads((output / "objects.json").read_bytes())
        manifest["objects"].append(
            {"id": "workspace_surfaces", "label": "visually reconstructed stationary workspace surfaces"}
        )
        (output / "objects.json").write_text(json.dumps(manifest, indent=2) + "\n")
    ET.indent(scene)
    scene.write(output / "scene.xml", encoding="utf-8", xml_declaration=True)
    with (output / "README.md").open("a", encoding="utf-8") as stream:
        stream.write(
            f"\nStatic metric landmarks were matched across eleven synchronized exterior video observations. Surface reconstruction used {len(points)} registered landmarks and {n} texture-validated planar triangles. Static surfaces outside the estimated working table are visual measurements. Table pixels require agreement across both cameras. Unseen regions remain uncertain.\n"
        )
    mujoco.MjModel.from_xml_path(str(output / "scene.xml"))
    return {"landmarks": len(points), "triangles": n, "table_texture_updated": texture is not None}


def reconstruct(
    inputs: Path,
    baseline: Path,
    output: Path,
    *,
    calibrate_materials: bool = False,
    fit_colored_blocks: bool = False,
    measure_pickup_motion: bool = False,
    project_support_appearance: bool = False,
) -> dict:
    """Write the completed, load-tested submission atomically to a new directory."""
    inputs, baseline, output = (Path(p).resolve() for p in (inputs, baseline, output))
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(baseline) or output.is_relative_to(inputs):
        raise ValueError("output must be outside the input and baseline directories")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".demo-workspace-", dir=output.parent) as scratch:
        candidate = Path(scratch) / "submission"
        if calibrate_materials:
            from .demo_materials import calibrate

            stereo = Path(scratch) / "stereo"
            evidence = _build(inputs, baseline, stereo)
            evidence["materials"] = calibrate(inputs, baseline, stereo, candidate)
        else:
            evidence = _build(inputs, baseline, candidate)
        if fit_colored_blocks:
            from .demo_solids import apply, detect

            observations = detect(inputs, baseline)
            fitted = Path(scratch) / "fitted"
            disposition = apply(observations, candidate, fitted)
            evidence["colored_blocks"] = {"observations": observations, "placement": disposition}
            if disposition["status"] == "revised":
                candidate = fitted
        if project_support_appearance:
            from .demo_surface_appearance import project_support

            colored = Path(scratch) / "observed-support"
            evidence["support_appearance"] = project_support(inputs, candidate, colored)
            candidate = colored
        if measure_pickup_motion:
            from .demo_motion import estimate

            evidence["pickup_motion"] = estimate(inputs, baseline)
        candidate.rename(output)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "baseline", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--calibrate-materials", action="store_true")
    parser.add_argument("--fit-colored-blocks", action="store_true")
    parser.add_argument("--measure-pickup-motion", action="store_true")
    parser.add_argument("--project-support-appearance", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            reconstruct(
                args.input,
                args.baseline,
                args.output,
                calibrate_materials=args.calibrate_materials,
                fit_colored_blocks=args.fit_colored_blocks,
                measure_pickup_motion=args.measure_pickup_motion,
                project_support_appearance=args.project_support_appearance,
            )
        )
    )
