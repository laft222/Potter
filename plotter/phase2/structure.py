"""KanjiVG component identity, instance placement and ordered stroke features."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.spatial.distance import cdist

from ..geometry import (
    CELL,
    arc_samples,
    evaluate,
    global_design,
    proper_crossings,
    stroke_family,
)
from ..phase12.curves import KNOTS
from ..stroke_metrics import curve_quality


def bounds(points):
    return np.array([points.min(axis=0), points.max(axis=0)])


def unit(v):
    return v / max(np.linalg.norm(v), 1e-8)


def normalized(graph):
    return graph / np.maximum(1e-8, graph.sum(axis=1, keepdims=True))


POSITIONS = (
    "left",
    "right",
    "top",
    "bottom",
    "kamae",
    "tare",
    "nyou",
    "outer",
    "inner",
)


def decompose(glyph):
    components = {x["component_id"]: x for x in glyph.components}
    memberships = defaultdict(list)
    dedup = {}
    for index, stroke in enumerate(glyph.strokes):
        ids = [
            i
            for i in stroke.component_path
            if i in components and components[i]["element"]
        ]
        valid = [
            i
            for i in ids
            if not (
                components[i]["element"] == glyph.character
                and components[i]["parent_id"] is None
            )
        ]
        chosen = valid[-1] if valid else (ids[0] if ids else None)
        node = components.get(chosen, {})
        meta = node.get("metadata", {})
        position = next(
            (
                components[k]["metadata"].get("position")
                for k in reversed(ids)
                if components[k]["metadata"].get("position")
            ),
            "solo",
        )
        token = meta.get("original") or node.get("element") or glyph.character
        # Noncontiguous pieces given a number and part by KanjiVG are one instance.
        if meta.get("part") and meta.get("number"):
            key = (node.get("parent_id"), token, position, meta["number"])
            chosen = dedup.setdefault(key, chosen)
        memberships[(chosen, token, position)].append(index)
    return [
        (token, placement, tuple(indexes))
        for (_, token, placement), indexes in memberships.items()
    ]


def features(glyph):
    strokes = glyph.strokes
    count = len(strokes)
    samples = np.array([arc_samples(s.cubics, 17) / CELL for s in strokes])
    knot_points = np.array([evaluate(s.cubics, KNOTS) for s in strokes])
    cloud = samples.reshape(-1, 2)
    center = samples.mean(axis=1)
    lo, hi = bounds(cloud)
    span = np.maximum(hi - lo, 0.025)
    length = np.linalg.norm(np.diff(samples, axis=1), axis=2).sum(axis=1)
    directions = np.array([unit(x[-1] - x[0]) for x in samples])
    occupancy = np.histogram2d(
        *np.clip(cloud, 0.0, 1.0).T, bins=4, range=((0, 1), (0, 1))
    )[0].ravel() / len(cloud)
    whole = np.r_[
        lo,
        hi,
        span,
        cloud.mean(axis=0),
        cloud.std(axis=0),
        min(count, 30) / 20.0,
        length.mean(),
        np.mean(abs(directions), axis=0),
        occupancy * 4.0,
    ]
    parts = decompose(glyph)
    matrix = np.zeros((count, len(parts)))
    component_rows, component_design = [], np.zeros((count, len(KNOTS), 2, 6))
    component_bounds = []
    for i, (_, position, indexes) in enumerate(parts):
        points = samples[list(indexes)].reshape(-1, 2)
        box = bounds(points)
        component_bounds.append(box)
        comp_span = np.maximum(box[1] - box[0], 0.03)
        midpoint = box.mean(axis=0)
        component_rows.append(
            np.r_[
                midpoint,
                comp_span,
                (midpoint - lo) / span - 0.5,
                comp_span / span,
                len(indexes) / count,
                len(indexes) / 14.0,
                [float(position == key) for key in POSITIONS],
            ]
        )
        matrix[list(indexes), i] = 1
        component_design[list(indexes)] = global_design(
            (knot_points[list(indexes)] - midpoint * CELL + CELL / 2).reshape(-1, 2)
        ).reshape(-1, len(KNOTS), 2, 6)
    by_stroke = matrix @ np.asarray(component_rows)
    near = np.exp(-cdist(center, center) / 0.20)
    same = matrix @ matrix.T
    np.fill_diagonal(near, 0)
    np.fill_diagonal(same, 0)
    near, same = normalized(near), normalized(same)
    rows = []
    for i, p in enumerate(samples):
        direction = directions[i]
        relative = (center[i] - lo) / span - 0.5
        q = length[i]
        angles = np.diff(np.unwrap(np.arctan2(*np.diff(p, axis=0)[:, ::-1].T)))
        rows.append(
            np.r_[
                relative,
                direction,
                q,
                p[0] - center[i],
                p[-1] - center[i],
                (p[[4, 8, 12]] - center[i]).ravel(),
                unit(p[3] - p[0]),
                unit(p[-1] - p[-4]),
                np.clip(angles.sum() / np.pi, -2, 2),
                np.clip(np.abs(angles).sum() / np.pi, 0, 3),
                i / max(count - 1, 1),
                near[i] @ directions,
                near[i] @ center - center[i],
                by_stroke[i, :8],
                whole[:14],
            ]
        )
    styles = np.column_stack(
        (
            np.ones(count),
            (center - lo) / span - 0.5,
            directions,
            length,
            np.arange(count) / max(count - 1, 1) - 0.5,
        )
    )
    return {
        "global": whole,
        "stroke": np.asarray(rows),
        "component": np.asarray(component_rows),
        "parts": parts,
        "component_design": component_design,
        "component_bounds": np.asarray(component_bounds),
        "assignment": matrix,
        "style": styles,
        "near": near,
        "contact": same,
        "family": [stroke_family(s) for s in strokes],
    }


class FeatureStore:
    def __init__(self, glyphs):
        self.glyphs = glyphs

    @lru_cache(maxsize=4096)
    def __call__(self, char):
        return features(self.glyphs[char])


def form_metrics(curves):
    points = np.array([arc_samples(c, 25) for c in curves])
    length = np.linalg.norm(np.diff(points, axis=1), axis=2).sum(axis=1)
    shape = []
    for curve, line, extent in zip(curves, points, length, strict=True):
        shape.append(curve_quality(curve, line, extent))
    crosses = {}
    contacts = {}
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            a, b = points[i], points[j]
            # Disjoint boxes cannot cross. Approximate connectivity from stroke endpoints.
            da, db = bounds(a), bounds(b)
            gap = np.maximum(da[0] - db[1], db[0] - da[1])
            if np.any(gap > 4):
                continue
            if not np.any(gap > 0):
                x = proper_crossings(a, b)[0]
                if len(x):
                    crosses[i, j] = len(x)
            touch = min(cdist(a[[0, -1]], b).min(), cdist(a, b[[0, -1]]).min())
            if touch <= 2.9:
                contacts[i, j] = True
    return {
        "lengths": length,
        "crosses": crosses,
        "contacts": contacts,
        "self": np.array([q["self_crossings"] for q in shape]),
        "sharp": np.array([q["sharp_turns"] for q in shape]),
        "reversals": np.array([q["turn_reversals"] for q in shape]),
        "outside": max(q["cell_outside_fraction"] for q in shape),
        "gap": max(q["seam_gap_max"] for q in shape),
    }


def check_change(base, result, strict=True):
    new_cross = sum(
        result["crosses"].get(key, 0) != n for key, n in base["crosses"].items()
    )
    new_cross += len(result["crosses"].keys() - base["crosses"].keys())
    lost = len(base["contacts"].keys() - result["contacts"].keys())
    ratio = result["lengths"] / np.maximum(base["lengths"], 0.06)
    return {
        "changed_crossings": new_cross,
        "lost_contacts": lost,
        "self": int(np.count_nonzero(result["self"] != base["self"])),
        "sharp": int(np.maximum(0, result["sharp"] - base["sharp"]).sum()),
        "reversals": int(np.maximum(0, result["reversals"] - base["reversals"]).sum()),
        "invalid_geometry": int(
            result["outside"] > max(1e-12, base["outside"])
            or result["gap"] > 1e-6
            or ratio.min() < (0.78 if strict else 0.63)
            or ratio.max() > (1.24 if strict else 1.43)
        ),
    }
