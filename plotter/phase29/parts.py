"""Component observations and writer-conditional estimates from different glyphs."""

from collections import defaultdict

import numpy as np

from ..geometry import arc_samples
from ..phase28.quality import paths_of
from ..phase28.tree import shape_boxes
from .layout import CANVAS, context, key, pose

SAMPLES = 13


def describe(curves, box):
    samples = np.stack([arc_samples(p, SAMPLES) for p in curves])
    size = np.maximum(np.ptp(box, axis=0), 1.0)
    return (samples - box.mean(0)) / max(size)


def feature_metrics(samples):
    a = np.asarray(samples)
    extent = np.maximum(np.ptp(a.reshape(-1, 2), axis=0), 0.005)
    delta = np.diff(a, axis=1)
    distance = np.linalg.norm(delta, axis=2)
    straight = np.linalg.norm(a[:, -1] - a[:, 0], axis=1)
    angles = np.unwrap(np.arctan2(delta[:, :, 1], delta[:, :, 0]), axis=1)
    gap = []
    for i, current in enumerate(a):
        for prior in a[:i]:
            gap.append(np.linalg.norm(current[:, None] - prior[None, :], axis=2).min())
    turn = np.abs(np.diff(angles, axis=1))
    return np.r_[
        distance.sum(1) / max(distance.sum(), 1e-6),
        straight / np.maximum(distance.sum(1), 1e-6),
        np.mean(turn, axis=1),
        np.cos(angles[:, 0]),
        np.sin(angles[:, 0]),
        np.mean(gap) if gap else 0.0,
        np.mean(np.asarray(gap) < 0.03) if gap else 0.0,
        np.log(extent[0] / extent[1]),
        a.mean((0, 1)),
    ]


def observations(rows, engine):
    for row in rows:
        shape = paths_of(row)
        tree = engine.structure(row["character"])
        nodes = tree["nodes"]
        coords = [arc_samples(p, 24) for p in shape]
        boxes = shape_boxes(nodes, coords)
        features, roles, types = context(tree)
        for i, node in enumerate(nodes):
            parent = boxes[node.parent] if i else CANVAS
            value = {
                "sample": row["sample"],
                "writer": row["writer"],
                "character": row["character"],
                "node": node.key,
                "kind": node.kind,
                "label": key(node),
                "element": node.element,
                "role": roles[i],
                "type": types[i],
                "count": len(node.indexes),
                "context_key": key(node) + "|" + roles[i],
                "features": features[i].tolist(),
                "pose": pose(boxes[i], parent).tolist(),
                "confidence": row["confidence"],
                "license": row["license"],
                "source_page": row["source_page"],
                "original_polygon": row["original_polygon"],
            }
            if node.kind == "stroke" or i and node.kind == "component":
                native = describe([shape[j] for j in node.indexes], boxes[i])
                value["shape"] = native.tolist()
            elif i == 0:
                # A standalone glyph is also a valid observation of a subcomponent elsewhere.
                value["shape"] = describe(shape, boxes[i]).tolist()
                value["label"] = f"component|{node.element}|{len(node.indexes)}"
            yield value


def _clusters(shapes):
    vector = shapes.reshape(len(shapes), -1)
    distance = ((vector[:, None] - vector[None, :]) ** 2).mean(2)
    medoid = np.argmin(distance.mean(1))
    far = np.argmax(distance[medoid])
    if len(shapes) < 4 or distance[medoid, far] < 0.009:
        return np.zeros(len(shapes), dtype=np.int64)
    return np.argmin(distance[[medoid, far]], axis=0)


class Bank:
    def __init__(self, items):
        self.named = defaultdict(list)
        self.structural = defaultdict(list)
        for entry in items:
            if "shape" not in entry:
                continue
            e = {
                **entry,
                "features": np.asarray(entry["features"]),
                "shape": np.asarray(entry["shape"]),
            }
            if e["label"]:
                self.named[e["label"]].append(e)
            self.structural[(e["kind"] == "stroke", e["type"], e["count"])].append(e)

    def retrieve(
        self, node, descriptor, index, character, writer, policy, similar=False
    ):
        x, roles, types = descriptor
        group = self.named.get(key(node), ())
        candidates = [r for r in group if r["character"] != character]
        route = "component"
        if not candidates and similar:
            structural = (node.kind == "stroke", types[index], len(node.indexes))
            candidates = [
                r
                for r in self.structural.get(structural, ())
                if r["character"] != character
            ]
            route = "stroke_pattern"
        if not candidates:
            return None
        ctx = x[index]
        dist = np.array(
            [
                np.linalg.norm((r["features"] - ctx)[:14])
                + float(r["role"] != roles[index]) * 0.40
                for r in candidates
            ]
        )
        quality = np.array([r["confidence"] for r in candidates])
        rank = dist + 0.42 * (1.0 - quality)
        same = np.array(
            [writer is not None and r["writer"] == writer for r in candidates]
        )
        distinct = len({r["character"] for i, r in enumerate(candidates) if same[i]})
        own = np.flatnonzero(same)
        neighbors = np.argsort(rank, kind="stable")
        pooled = (neighbors[~same[neighbors]] if any(~same) else neighbors)[:12]
        if len(own):
            own = own[np.argsort(rank[own], kind="stable")][:12]
            selected = own
        else:
            selected = pooled
        shapes = np.stack([candidates[i]["shape"] for i in selected])
        primary = selected[0]
        if policy == "example":
            output = shapes[0]
        else:
            cluster = _clusters(shapes)
            if policy == "cluster":
                membership = cluster == cluster[0]
                choice = np.flatnonzero(membership)
                relevant = shapes[choice].reshape(len(choice), -1)
                distances = ((relevant[:, None] - relevant[None, :]) ** 2).mean((1, 2))
                winner = choice[np.argmin(distances + 0.035 * rank[selected[choice]])]
                output, primary = shapes[winner], selected[winner]
            else:
                gain = distinct / (distinct + 1.5)
                w = np.exp(-rank[selected] * 2.5)
                specific = np.average(shapes, axis=0, weights=w)
                common = np.stack([candidates[i]["shape"] for i in pooled])
                background = np.average(
                    common, axis=0, weights=np.exp(-rank[pooled] * 2.5)
                )
                output = background + gain * (specific - background)
        exemplar = candidates[primary]
        return output, {
            "route": route,
            "sample": exemplar["sample"],
            "writer": exemplar["writer"],
            "character": exemplar["character"],
            "source_node": exemplar["node"],
            "writer_distinct_characters": distinct,
            "neighbor_count": len(candidates),
            "policy": policy,
        }


def fill(points, box, preserve_aspect=False):
    flat = points.reshape(-1, 2)
    span = np.maximum(np.ptp(flat, axis=0), 0.025)
    midpoint = (flat.min(0) + flat.max(0)) / 2
    if preserve_aspect:
        scale = np.ptp(box, axis=0) / span
        # A geometrically flat stroke should be filled along its nonzero axis.
        scale = min(scale[np.ptp(flat, axis=0) >= 0.025], default=0.0)
        return (points - midpoint) * scale + box.mean(0)
    return (points - midpoint) / span * np.ptp(box, axis=0) + box.mean(0)
