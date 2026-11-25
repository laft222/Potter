"""Predict relative poses, then allocate their shared parent space."""

from collections import defaultdict

import numpy as np

from ..phase28.tree import ROLES_KVG

ROLES = ("root", "left", "right", "top", "bottom", "enclosure", "inside", "middle", "")
ROLE_CODES = np.eye(len(ROLES))
CANVAS = np.array([[0.0, 0.0], [109.0, 109.0]])


def key(node):
    return f"{node.kind}|{node.element}|{len(node.indexes)}" if node.element else ""


def context(tree):
    """Only topology, stroke types/counts and explicit SVG tags enter the new model."""
    nodes, children = tree["nodes"], tree["children"]
    roles = ["root", *(ROLES_KVG.get(node.tag, "") for node in nodes[1:])]
    features = []
    kinds = {n.indexes[0]: n.element for n in nodes if n.kind == "stroke"}
    types = []
    for i, n in enumerate(nodes):
        family = children[n.parent] if n.parent >= 0 else [0]
        peers = [j for j in family if j != i]
        parent_load = len(nodes[n.parent].indexes) if n.parent >= 0 else len(n.indexes)
        load = len(n.indexes)
        features.append(
            np.r_[
                1.0,
                min(load, 32) / 32.0,
                load / parent_load,
                min(parent_load, 32) / 32.0,
                n.depth / 7,
                len(children[i]) / 10,
                len(peers) / 10,
                family.index(i) / max(len(peers), 1),
                sum(nodes[j].element == n.element for j in peers) / max(len(peers), 1),
                sum(roles[j] in {"left", "right"} for j in family) / len(family),
                sum(roles[j] in {"top", "bottom"} for j in family) / len(family),
                float(any(roles[j] == "enclosure" for j in family)),
                float(n.kind == "character"),
                float(n.kind == "stroke"),
                ROLE_CODES[ROLES.index(roles[i])],
            ]
        )
        types.append("/".join(kinds[j] for j in n.indexes))
    return np.stack(features), roles, types


def pose(box, parent):
    space = np.maximum(np.ptp(parent, axis=0), 1.0)
    span = np.minimum(np.maximum(np.ptp(box, axis=0), 1.0) / space, 1.0)
    center = (box.mean(0) - parent[0]) / space
    return np.r_[center, np.log(span)]


def estimate(examples):
    x, y, weight = map(np.asarray, zip(*examples, strict=True))
    regularization = np.eye(x.shape[1]) * 1.5
    regularization[0, 0] = 0.02
    return np.linalg.solve(
        x.T @ (x * weight[:, None]) + regularization, x.T @ (y * weight[:, None])
    )


def effects(rows, shrink):
    grouped = defaultdict(list)
    for label, value, weight in rows:
        if label:
            grouped[label].append((value, weight))
    return {
        label: (
            sum(v * w for v, w in points) / (shrink + sum(w for _, w in points))
        ).tolist()
        for label, points in grouped.items()
    }


def fit(items):
    rows = [(e["features"], np.asarray(e["pose"]), e["confidence"]) for e in items]
    beta = estimate(rows)
    residual = [y - x @ beta for x, y, _ in rows]
    part = effects(
        [
            (e["context_key"], r, e["confidence"])
            for e, r in zip(items, residual, strict=True)
            if e["kind"] != "character"
        ],
        5.0,
    )
    return {"beta": beta.tolist(), "parts": part}


def preferences(model, items, style=1.0):
    delta = []
    for item in items:
        x = np.array(item["features"])
        shared = x @ model["beta"] + np.array(
            model["parts"].get(item["context_key"], [0.0] * 4)
        )
        delta.append((item, np.asarray(item["pose"]) - shared))
    return {
        "all": effects(
            [(e["writer"], d, e["confidence"]) for e, d in delta], 15 / style
        ),
        "parts": effects(
            [
                (e["writer"] + "|" + e["context_key"], d, e["confidence"])
                for e, d in delta
            ],
            5 / style,
        ),
    }


def primary_axis(roles):
    if "left" in roles and "right" in roles:
        return 0
    if "top" in roles and "bottom" in roles:
        return 1
    return None


def allocate(target, axis, order):
    """Use one common width/height budget for ordered siblings; keep learned signed gaps."""
    packed = target.copy()
    if axis is None:
        return packed
    lo, hi = target[order, 0, axis], target[order, 1, axis]
    span = hi - lo
    if len(order) < 2 or span.sum() < 0.001:
        return packed
    gaps = np.clip(lo[1:] - hi[:-1], -0.09, 0.24)
    start, end = max(0.0, min(lo)), min(1.0, max(hi))
    available = max(end - start, 0.24)
    minimum = np.minimum(span * 0.7, 0.14)
    free = max(available - sum(gaps) - sum(minimum), 0.03)
    sizes = minimum + free * span / span.sum()
    # Translate together if the stationary support would cross the parent's edge.
    total = sum(sizes) + sum(gaps)
    edge = min(start, max(1.0 - total, 0.0))
    for j, i in enumerate(order):
        packed[i, :, axis] = (edge, min(edge + sizes[j], 1.0))
        edge += sizes[j] + (gaps[j] if j < len(gaps) else 0.0)
    return packed


def plan(tree, descriptor, model, residual, writer, reference=None, anchor=0.0):
    x, roles, _ = descriptor
    shapes = x @ model["beta"]
    nodes = tree["nodes"]
    for i, node in enumerate(nodes):
        label = key(node) + "|" + roles[i]
        shapes[i] += model["parts"].get(label, np.zeros(4))
        if writer:
            shapes[i] += residual["all"].get(writer, np.zeros(4))
            shapes[i] += residual["parts"].get(writer + "|" + label, np.zeros(4))
    if anchor:
        source = np.stack(
            [
                pose(reference[i], reference[n.parent] if i else CANVAS)
                for i, n in enumerate(nodes)
            ]
        )
        shapes = (1.0 - anchor) * shapes + anchor * source
    spans = np.exp(np.clip(shapes[:, 2:], -5, 0))
    center = np.clip(shapes[:, :2], spans / 2, 1 - spans / 2)
    local = np.stack((center - spans / 2, center + spans / 2), axis=1)
    if anchor < 1.0:
        for children in tree["children"]:
            members = [roles[j] for j in children]
            axis = primary_axis(members)
            if axis is None:
                continue
            order = sorted(
                children,
                key=lambda i: (
                    {"left": 0, "top": 0, "right": 2, "bottom": 2}.get(roles[i], 1),
                    center[i, axis],
                ),
            )
            packed = allocate(local, axis, order)
            local[children] = (1 - anchor) * packed[children] + anchor * local[children]
    result = []
    for i, node in enumerate(nodes):
        parent = CANVAS if i == 0 else result[node.parent]
        if i and node.indexes == nodes[node.parent].indexes:
            result.append(parent)
        else:
            result.append(parent[0] + local[i] * np.ptp(parent, axis=0))
    return np.stack(result)
