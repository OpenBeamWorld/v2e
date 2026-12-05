# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Read the authored material geometry of a generated native object without loading the engine."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import itertools
import math
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

from openbeam_v2e.schema import jsonio


def _member(archive, name):
    matches = [entry for entry in archive.infolist() if entry.filename == name]
    if len(matches) != 1 or not 0 < matches[0].file_size <= 32 * 1024 * 1024:
        raise ValueError(f"expected one nonempty {name} of at most 32 MiB")
    return jsonio.loads(archive.read(matches[0]).decode("utf-8"))


def _identity(manifest):
    objects = manifest.get("objects") if isinstance(manifest, dict) else None
    if not isinstance(objects, list) or len(objects) != 1 or not isinstance(objects[0], dict):
        raise ValueError("manifest needs exactly one object")
    obj = objects[0]
    bodies, label = obj.get("body_names"), obj.get("label")
    if (obj.get("id") != "object" or not isinstance(label, str) or not label.strip()
            or not isinstance(bodies, list) or len(bodies) != 1 or not isinstance(bodies[0], str)
            or re.fullmatch(r"[A-Za-z0-9_-]+", bodies[0]) is None):
        raise ValueError("manifest needs id 'object', a label and one native actor name")
    return bodies[0], label


def _rows(part, section, header):
    rows = part.get(section)
    if not isinstance(rows, list) or not rows or rows[0] != header:
        raise ValueError(f"unsupported native {section} header")
    props = {}
    for row in rows[1:]:
        if isinstance(row, dict):
            props.update(row)
        elif isinstance(row, list) and len(row) == len(header):
            yield row, props
        else:
            raise ValueError(f"invalid native {section} row")


def _check_rest_nodes(material, nodes):
    """Check the named lattice at the native writer's five decimal places."""
    shape, points = material.get("shape_xyz"), material["rest_nodes_m"]
    if (not isinstance(shape, list) or len(shape) != 3
            or any(type(n) is not int or not 1 <= n <= 9 for n in shape)):
        raise ValueError("invalid tissue lattice shape")
    nx, ny, nz = shape
    count = (nx + 1) * (ny + 1) * (nz + 1)
    if not isinstance(points, list) or len(points) != count or len(nodes) != count:
        raise ValueError("rest_nodes_m needs one local XYZ triple per lattice node")
    names = (f"f{x}{y}{z}" for z in range(nz + 1) for y in range(ny + 1) for x in range(nx + 1))
    grid = []
    for name, p in zip(names, points):
        if (not isinstance(p, list) or len(p) != 3
                or not all(type(v) in (int, float) and math.isfinite(v) for v in p)):
            raise ValueError("rest_nodes_m requires finite XYZ coordinates")
        rounded = [round(v, 5) for v in p]
        if rounded != nodes.get(name):
            raise ValueError(f"rest_nodes_m differs from native node {name}")
        # Integer units of 10 micrometres keep coplanar corners exactly coplanar.
        try:
            grid.append(tuple(round(v * 100_000) for v in rounded))
        except OverflowError as exc:
            raise ValueError("rest_nodes_m exceeds native coordinate precision") from exc
    strides = (1, nx + 1, (nx + 1) * (ny + 1))
    for x, y, z in itertools.product(range(nx), range(ny), range(nz)):
        # Each walk along the body diagonal spans one tetrahedron. Ordering
        # its directed edges by axis gives a positive reference orientation.
        for order in itertools.permutations(range(3)):
            i = x + y * strides[1] + z * strides[2]
            edges = [None] * 3
            for axis in order:
                j = i + strides[axis]
                edges[axis] = [b - a for a, b in zip(grid[i], grid[j])]
                i = j
            a, b, c = edges
            determinant = (a[0] * (b[1] * c[2] - b[2] * c[1])
                           + a[1] * (b[2] * c[0] - b[0] * c[2])
                           + a[2] * (b[0] * c[1] - b[1] * c[0]))
            if determinant <= 0:
                raise ValueError("rest_nodes_m requires positive native tetrahedral volumes")


def read_material(package: Path, objects: Path | None = None, *, expected_body: str | None = None,
                  for_native_run: bool = False) -> dict:
    """Validate identity and free connectivity. Disconnected fixed camera mounts carry no material."""
    if expected_body is not None and (not isinstance(expected_body, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", expected_body)):
        raise ValueError("expected_body must be a native actor identifier")
    with Path(package).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        stream.seek(0)
        try:
            with ZipFile(stream) as archive:
                embedded = _identity(_member(archive, "objects.json")) if "objects.json" in archive.namelist() else None
                identity = _identity(jsonio.load(objects)) if objects else embedded
                if identity is None and expected_body is not None:
                    # The legacy SO-101 receipt identifies its foam slot without a manifest.
                    identity = (expected_body, expected_body)
                if identity is None:
                    raise ValueError("supply objects.json for a package with no embedded object manifest")
                if embedded is not None and identity != embedded:
                    raise ValueError("external and embedded object manifests disagree")
                body, label = identity
                if expected_body is not None and body != expected_body:
                    raise ValueError("manifest actor differs from the native trial's expected body")
                document = _member(archive, f"vehicles/{body}/{body}.jbeam")
                material_path = f"vehicles/{body}/tissue_material.json"
                material = {}
                if body == "so101_foam" and material_path in archive.namelist():
                    material = _member(archive, material_path)
        except BadZipFile as exc:
            raise ValueError("invalid native package ZIP") from exc
    part = document.get(body) if isinstance(document, dict) else None
    if not isinstance(part, dict) or part.get("slotType") != "main":
        raise ValueError("manifest body must identify a native main part")
    positions, masses, free = {}, {}, {}
    for (name, *xyz), props in _rows(part, "nodes", ["id", "posX", "posY", "posZ"]):
        mass = props.get("nodeWeight")
        if (not isinstance(name, str) or not name or name in positions or
                not all(type(v) in (float, int) and math.isfinite(v) for v in xyz) or
                type(mass) not in (float, int) or not math.isfinite(mass) or mass <= 0 or
                type(props.get("fixed", False)) is not bool):
            raise ValueError("invalid native node identity, coordinates, fixed flag or mass")
        positions[name] = xyz
        if not props.get("fixed", False):
            masses[name], free[name] = mass, xyz
    if len(free) < 3:
        raise ValueError("a material surface needs three or more free nodes")
    if isinstance(material, dict) and "rest_nodes_m" in material:
        _check_rest_nodes(material, free)
    graph, links, beam_count = defaultdict(set), [], 0
    for (a, b), _ in _rows(part, "beams", ["id1:", "id2:"]):
        if (not isinstance(a, str) or not isinstance(b, str) or a not in positions or b not in positions
                or positions[a] == positions[b] or (a in free) != (b in free)):
            raise ValueError("invalid beam or free material tethered to a fixed node")
        beam_count += 1
        if a in free:
            links.append([a, b])
            graph[a].add(b)
            graph[b].add(a)
    seen, pending = set(), [next(iter(free))]
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(graph[node] - seen)
    if seen != set(free):
        raise ValueError("native material nodes must form one beam-connected object")
    triangles = []
    for tri, _ in _rows(part, "triangles", ["id1:", "id2:", "id3:"]):
        if not all(isinstance(n, str) and n in free for n in tri) or len(set(tri)) != 3:
            raise ValueError("invalid native collision triangle")
        a, b, c = (free[n] for n in tri)
        u = [b[i] - a[i] for i in range(3)]
        v = [c[i] - a[i] for i in range(3)]
        if not any(u[i] * v[(i + 1) % 3] != v[i] * u[(i + 1) % 3] for i in range(3)):
            raise ValueError("degenerate native collision triangle")
        triangles.append(tri)
    if not triangles:
        raise ValueError("missing native collision surface")
    # OpenBeam stores at most MAX_CABS enabled triangles on one live actor.
    # Geometry-only comparisons can still measure the submitted surface.
    if for_native_run and len(triangles) > 3000:
        raise ValueError(f"native actor has {len(triangles)} enabled triangles, exceeding the 3000-triangle limit")
    return {"body": body, "label": label, "package_sha256": digest.hexdigest(), "nodes": free, "masses_kg": masses,
            "triangles": triangles, "beams": links, "counts": {"authored_nodes": len(positions),
            "free_nodes": len(free), "beams": beam_count, "collision_faces": len(triangles)}}
