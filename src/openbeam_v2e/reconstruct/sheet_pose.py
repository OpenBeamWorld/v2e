# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Pose a free planar triangular MJCF sheet for a vertical tool approach."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np


def _direct_sheet(root):
    sections = {"compiler", "option", "size", "visual", "statistic", "asset", "worldbody"}
    if root.tag != "mujoco" or any(node.tag not in sections for node in root if isinstance(node.tag, str)):
        raise ValueError("expected a self-contained MJCF with one freely moving sheet")
    if any(node.tag in {"include", "attach", "plugin"} or any(k.startswith("file") for k in node.attrib)
           for node in root.iter()):
        raise ValueError("external files, includes and plugins are unsupported")
    worlds = root.findall("worldbody")
    if len(worlds) != 1 or [n.tag for n in worlds[0] if isinstance(n.tag, str)] != ["flexcomp"]:
        raise ValueError("worldbody must contain only the direct sheet, without fixtures")
    flex = worlds[0].find("flexcomp")
    if flex.get("type") != "direct" or flex.get("dim") != "2" or flex.get("dof", "full") != "full":
        raise ValueError("expected a direct two-dimensional flexcomp with full DOFs")
    attributes = {"name", "type", "dim", "dof", "point", "element", "pos", "mass", "radius",
                  "rgba", "group", "material", "texcoord"}
    if set(flex.attrib) - attributes:
        raise ValueError("unsupported flexcomp attribute or transform")
    if any(n.tag not in {"contact", "edge", "elasticity"} for n in flex if isinstance(n.tag, str)):
        raise ValueError("sheet must be free of pins and unsupported flexcomp children")
    return flex


def _face_up(points, faces):
    if len(points) < 3 or not len(faces) or np.any(faces < 0) or np.any(faces >= len(points)):
        raise ValueError("expected at least one valid indexed triangle")
    centroid = points.mean(axis=0)
    centered = points - centroid
    triangles = centered[faces]
    areas = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(areas, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths == 0):
        raise ValueError("sheet contains a degenerate triangle")
    largest = int(np.argmax(lengths))
    normal = areas[largest] / lengths[largest]
    # All vertices must be coplanar; a reversed face can also be a flat fold.
    tol = 1e-9 * np.linalg.norm(np.ptp(points, axis=0))
    if np.max(np.abs((centered - triangles[largest, 0]) @ normal)) > tol or np.any(areas @ normal <= 0):
        raise ValueError("expected a planar sheet with consistently wound triangles")
    up = np.array([0., 0., 1.])
    axis = np.cross(normal, up)
    sine = np.linalg.norm(axis)
    cosine = normal[2]
    if sine <= 32 * np.finfo(float).eps:
        rotation = np.eye(3) if cosine > 0 else np.diag([1., -1., -1.])
    else:
        x, y, z = axis / sine
        cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        rotation = np.eye(3) + sine * cross + (1 - cosine) * (cross @ cross)
    return centered @ rotation.T + centroid, rotation, centroid


def pose_sheet(source: Path, destination: Path) -> dict:
    """Write a new standalone MJCF, rotating its rest surface rigidly about the vertex centroid."""
    source, destination = Path(source), Path(destination)
    original = source.read_bytes()
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True, insert_pis=True))
    root = ET.fromstring(original, parser=parser)
    flex = _direct_sheet(root)
    points = np.array(flex.get("point", "").split(), dtype=float).reshape(-1, 3)
    faces = np.array(flex.get("element", "").split(), dtype=np.int64).reshape(-1, 3)
    offset = np.array(flex.get("pos", "0 0 0").split(), dtype=float)
    if not np.isfinite(points).all() or offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("expected finite 3-D rest points and a finite translation")
    posed, rotation, centroid = _face_up(points, faces)
    output = original
    if not np.array_equal(rotation, np.eye(3)):
        flex.set("point", " ".join(format(v, ".17g") for v in posed.ravel()))
        output = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    # A second invocation or interrupted write must never replace a submitted asset.
    staged = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
    temp = Path(staged.name)
    try:
        with staged:
            staged.write(output)
        os.link(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
    return {"source_sha256": hashlib.sha256(original).hexdigest(),
            "output_sha256": hashlib.sha256(output).hexdigest(),
            "vertices": len(points), "triangles": len(faces), "rotation": rotation.tolist(),
            "world_vertex_centroid_m": (centroid + offset).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="standalone direct triangular MJCF")
    parser.add_argument("destination", type=Path, help="new XML file for the posed sheet")
    args = parser.parse_args()
    try:
        proof = pose_sheet(args.source, args.destination)
    except (ValueError, ET.ParseError, OSError) as err:
        parser.exit(1, f"{parser.prog}: {err}\n")
    print(json.dumps(proof, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
