"""Retain nested KanjiVG groups, even when labels or single components repeat."""

from dataclasses import dataclass

import numpy as np

from ..geometry import arc_samples
from ..phase25.common import bounds
from ..stroke_metrics import pair_geometry

ROLES = (
    "root",
    "left",
    "right",
    "top",
    "bottom",
    "enclosure",
    "inside",
    "middle",
    "overlap",
)
ROLES_KVG = {
    "nyou": "enclosure",
    "tare": "enclosure",
    "kamae": "enclosure",
    "kakomi": "enclosure",
    "hanging": "enclosure",
    "left": "left",
    "right": "right",
    "top": "top",
    "bottom": "bottom",
    "middle": "middle",
    "inner": "inside",
    "inside": "inside",
}


@dataclass(frozen=True)
class Node:
    key: str
    element: str
    parent: int
    depth: int
    kind: str
    indexes: tuple
    tag: str


def tree(glyph):
    groups = {r["component_id"]: r for r in glyph.components}
    records = []
    canonical = {None: 0}
    if len(glyph.components):
        roots = [r for r in glyph.components if r["parent_id"] is None]
        if len(roots) == 1 and roots[0]["element"] == glyph.character:
            canonical[roots[0]["component_id"]] = 0
    records.append(
        Node(
            "root",
            glyph.character,
            -1,
            0,
            "character",
            tuple(range(len(glyph.strokes))),
            "root",
        )
    )
    for key, row in groups.items():
        if key in canonical:
            continue
        indexes = tuple(
            i for i, p in enumerate(glyph.strokes) if key in p.component_path
        )
        if not indexes:
            continue
        parent = canonical[row["parent_id"]]
        records.append(
            Node(
                key,
                row["element"] or "",
                parent,
                records[parent].depth + 1,
                "component",
                indexes,
                row["metadata"].get("position", ""),
            )
        )
        canonical[key] = len(records) - 1
    for i, s in enumerate(glyph.strokes):
        parent = canonical[s.component_path[-1]] if s.component_path else 0
        records.append(
            Node(
                s.id,
                s.kind or "",
                parent,
                records[parent].depth + 1,
                "stroke",
                (i,),
                "",
            )
        )
    return records


def shape_boxes(nodes, samples):
    return np.stack(
        [bounds(np.concatenate([samples[i] for i in n.indexes])) for n in nodes]
    )


def dimensions(box):
    return np.maximum(box[1] - box[0], 3.0)


def component_children(nodes):
    children = [[] for _ in nodes]
    for i, n in enumerate(nodes[1:], 1):
        children[n.parent].append(i)
    return children


def spatial_role(node, box, parent):
    if node.tag in ROLES_KVG:
        return ROLES_KVG[node.tag]
    dx, dy = (box.mean(0) - parent.mean(0)) / dimensions(parent)
    if abs(dx) > 0.13 and abs(dx) > abs(dy) * 0.88:
        return "left" if dx < 0 else "right"
    if abs(dy) > 0.13:
        return "top" if dy < 0 else "bottom"
    return (
        "overlap" if np.all(dimensions(box) > 0.79 * dimensions(parent)) else "middle"
    )


def feature_rows(nodes, boxes, samples, children):
    result = []
    roles = []
    for i, (n, box) in enumerate(zip(nodes, boxes, strict=True)):
        parent = (
            boxes[n.parent] if n.parent >= 0 else np.array([[0.0, 0.0], [109.0, 109.0]])
        )
        size = dimensions(box)
        loc = (box.mean(0) - parent.mean(0)) / dimensions(parent)
        role = "root" if i == 0 else spatial_role(n, box, parent)
        roles.append(role)
        siblings = children[n.parent] if n.parent >= 0 else [0]
        neighbors = [j for j in siblings if j != i]
        nearest = min(
            [np.linalg.norm(box.mean(0) - boxes[j].mean(0)) / 109 for j in neighbors],
            default=0.0,
        )
        span = np.ptp(parent, axis=0)
        density = len(n.indexes) / max(np.prod(size) / 100.0, 0.4)
        first = samples[n.indexes[0]]
        heading = (first[-1] - first[0]) / max(
            np.linalg.norm(first[-1] - first[0]), 1.0
        )
        gap = (
            min(
                [
                    float(
                        np.maximum(
                            np.maximum(boxes[j][0] - box[1], box[0] - boxes[j][1]), 0
                        ).max()
                    )
                    for j in neighbors
                ],
                default=0.0,
            )
            / 109.0
        )
        result.append(
            np.r_[
                1.0,
                loc,
                np.log(size / dimensions(parent)),
                size / 109.0,
                span / 109.0,
                n.depth / 6.0,
                len(n.indexes) / 20.0,
                len(neighbors) / 8.0,
                len(children[i]) / 8.0,
                min(density, 6.0) / 6.0,
                nearest,
                gap,
                heading,
                [float(role == r) for r in ROLES],
                [float(n.kind == k) for k in ("character", "component", "stroke")],
            ]
        )
    return np.stack(result), roles


def connections(samples):
    relationships = []
    for i, a in enumerate(samples):
        for j in range(i + 1, len(samples)):
            b = samples[j]
            if np.any(a.max(0) + 3.0 < b.min(0)) or np.any(b.max(0) + 3.0 < a.min(0)):
                continue
            _, crossing, contact = pair_geometry(a, b)
            if len(crossing):
                relationships.append((i, j, True, tuple(crossing[0][:2])))
            elif contact is not None:
                relationships.append((i, j, False, tuple(contact[:2])))
    return relationships


def info(glyph):
    nodes = tree(glyph)
    samples = [arc_samples(s.cubics, 28) for s in glyph.strokes]
    boxes = shape_boxes(nodes, samples)
    children = component_children(nodes)
    features, roles = feature_rows(nodes, boxes, samples, children)
    immediate = [roles[i] for i in children[0] if nodes[i].kind == "component"]
    if "enclosure" in immediate:
        structure = "enclosure"
    elif "left" in immediate and "right" in immediate:
        structure = "left_right"
    elif "top" in immediate and "bottom" in immediate:
        structure = "top_bottom"
    else:
        structure = "mixed" if len(immediate) > 1 else "single"
    return {
        "nodes": nodes,
        "boxes": boxes,
        "children": children,
        "features": features,
        "roles": roles,
        "structure": structure,
        "samples": samples,
    }


def component_key(node):
    return (
        (
            node.element,
            "stroke" if node.kind == "stroke" else "component",
            len(node.indexes),
        )
        if node.element
        else None
    )


def placements(nodes, ref, observed):
    out = []
    for i, n in enumerate(nodes):
        p = n.parent
        a = ref[p] if p >= 0 else np.array([[0, 0], [109, 109]], float)
        b = observed[p] if p >= 0 else a
        r = (ref[i].mean(0) - a.mean(0)) / dimensions(a)
        v = (observed[i].mean(0) - b.mean(0)) / dimensions(b)
        out.append(
            np.r_[
                v - r,
                np.log(dimensions(observed[i]) / dimensions(b))
                - np.log(dimensions(ref[i]) / dimensions(a)),
            ]
        )
    return np.stack(out)


def place(root, nodes, reference, innovation):
    locations = []
    for i, n in enumerate(nodes):
        parent = n.parent
        src = root if parent < 0 else reference[parent]
        dst = root if parent < 0 else locations[parent]
        if parent >= 0 and n.indexes == nodes[parent].indexes:
            locations.append(dst)
            continue
        size = dimensions(dst)
        center = (
            dst.mean(0)
            + (
                (reference[i].mean(0) - src.mean(0)) / dimensions(src)
                + np.clip(innovation[i, :2], -0.16, 0.16)
            )
            * size
        )
        span = (
            dimensions(reference[i])
            / dimensions(src)
            * size
            * np.exp(np.clip(innovation[i, 2:], -0.36, 0.36))
        )
        locations.append(np.stack((center - span / 2, center + span / 2)))
    return np.stack(locations)


def maps(paths, old, new):
    return [
        (p - old.mean(0)) * dimensions(new) / dimensions(old) + new.mean(0)
        for p in paths
    ]
