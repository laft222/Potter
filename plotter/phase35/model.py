"""Ordered stroke regression with additive writer, component and local shape fields."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from ..geometry import arc_samples
from ..phase23.geometry import polyline

POINTS = 25


def samples(paths):
    return np.asarray([arc_samples(p, POINTS) for p in paths])


def component_groups(glyph):
    tags = {r["component_id"]: r["element"] for r in glyph.components}
    return [
        tuple(
            (key, tags[key])
            for key in s.component_path
            if tags[key] and tags[key] != glyph.character
        )
        for s in glyph.strokes
    ]


def describe(glyph, points):
    groups = component_groups(glyph)
    labels = []
    features = []
    for i, (s, p) in enumerate(zip(glyph.strokes, points, strict=True)):
        label = groups[i][0][1] if groups[i] else ""
        key = groups[i][0][0] if groups[i] else None
        siblings = [
            j for j, g in enumerate(groups) if key is not None and g and g[0][0] == key
        ]
        center = p.mean(0)
        span = max(np.ptp(p, axis=0).max(), 2.0)
        frame = points[siblings].reshape(-1, 2) if siblings else points.reshape(-1, 2)
        local = (center - frame.min(0)) / np.maximum(np.ptp(frame, axis=0), 5)
        features.append(
            np.r_[
                (p[::4] - center).ravel() / span,
                local * 0.65,
                center / 180,
                np.log(span) / 6,
            ]
        )
        labels.append((glyph.character, i, label, s.kind or ""))
    return np.asarray(features), labels


def design(p):
    return np.concatenate([np.ones((*p.shape[:-1], 1)), p / 54.5], axis=-1)


def kernel(x, labels, y, others, *, components, identity):
    r = np.exp(-cdist(x, y, "sqeuclidean") / 0.6)
    a, b = np.asarray(labels, dtype=object), np.asarray(others, dtype=object)
    kind = (a[:, None, 3] == b[None, :, 3]) & (a[:, None, 3] != "")
    out = r * (0.58 + 0.42 * kind)
    if components:
        shared = (a[:, None, 2] == b[None, :, 2]) & (a[:, None, 2] != "")
        out += 0.85 * shared * r
    if identity:
        same = (a[:, None, 0] == b[None, :, 0]) & (a[:, None, 1] == b[None, :, 1])
        out += 4 * same
    return out


def placements(glyph, points):
    groups = {}
    for i, lineage in enumerate(component_groups(glyph)):
        if lineage:
            key, tag = lineage[0]
            groups.setdefault((key, tag), []).append(i)
    if len(groups) < 2:
        return
    center = points.reshape(-1, 2).mean(0)
    scale = np.maximum(np.ptp(points.reshape(-1, 2), axis=0), 4)
    for (_, tag), ids in groups.items():
        pos = (points[ids].mean((0, 1)) - center) / scale
        axis = int(abs(pos[1]) > abs(pos[0]))
        role = "center" if abs(pos[axis]) < 0.14 else f"{axis}:{pos[axis] > 0}"
        yield tag, role, ids


def placement_delta(model, glyph, x):
    values = np.zeros_like(x)
    for tag, role, ids in placements(glyph, x):
        key = (tag, role)
        if key in model:
            values[ids] = model[key]
        elif (tag, "*") in model:
            values[ids] = 0.55 * model[tag, "*"]
    return values


@dataclass
class StrokeField:
    affine: np.ndarray
    features: np.ndarray
    labels: list
    coefficients: np.ndarray
    components: bool
    identity: bool
    placement: dict

    @classmethod
    def fit(cls, examples, *, components=True, identity=False, hierarchy=False):
        if not examples:
            raise ValueError("At least one support example is required")
        source, destination, features, labels, weights = [], [], [], [], []
        ranges = []
        for glyph, canonical, observed, confidence in examples:
            x, y = samples(canonical), samples(observed)
            feats, tags = describe(glyph, x)
            ranges.append((glyph, slice(len(source), len(source) + len(x))))
            source.extend(x)
            destination.extend(y)
            features.extend(feats)
            labels.extend(tags)
            weights.extend([max(0.1, confidence)] * len(x))
        x, y, features, weights = map(
            np.asarray, (source, destination, features, weights)
        )
        affine_x = design(x).reshape(-1, 3)
        matrix = np.repeat(weights, POINTS)
        delta = (y - x).reshape(-1, 2)
        affine = solve(
            affine_x.T @ (affine_x * matrix[:, None]) + np.diag([6, 18, 18]),
            affine_x.T @ (delta * matrix[:, None]),
            assume_a="pos",
        )
        residual = y - x - design(x) @ affine
        centers = {}
        if hierarchy:
            for glyph, segment in ranges:
                for tag, role, ids in placements(glyph, x[segment]):
                    offset = residual[segment][ids].mean((0, 1)) - residual[
                        segment
                    ].mean((0, 1))
                    for k in ((tag, role), (tag, "*")):
                        centers.setdefault(k, []).append(offset)
        placement = {
            k: np.clip(np.sum(v, axis=0) / (len(v) + 3), -9, 9)
            for k, v in centers.items()
        }
        for glyph, segment in ranges:
            residual[segment] -= placement_delta(placement, glyph, x[segment])
        gram = kernel(
            features, labels, features, labels, components=components, identity=identity
        )
        coefficients = solve(
            gram + np.diag(0.26 / weights), residual.reshape(len(x), -1), assume_a="pos"
        )
        return cls(
            affine, features, labels, coefficients, components, identity, placement
        )

    def predict(self, glyph, canonical, strength=1.0):
        x = samples(canonical)
        feats, tags = describe(glyph, x)
        k = kernel(
            feats,
            tags,
            self.features,
            self.labels,
            components=self.components,
            identity=self.identity,
        )
        delta = design(x) @ self.affine + (k @ self.coefficients).reshape(x.shape)
        delta += placement_delta(self.placement, glyph, x)
        y = x + strength * delta
        return [polyline(p, smooth=True) for p in y]
