"""Static geometry in a common isotropic frame, with explicit missing features."""

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from ..geometry import arc_samples

SAMPLES = 29
FEATURES = ("turn", "angle", "aspect", "centroid", "whitespace", "stroke_gap")
GRID = (np.indices((21, 21)).reshape(2, -1).T + 0.5) / 21


def sample(paths):
    return [arc_samples(p, SAMPLES) for p in paths]


def resample(strokes):
    result = []
    for stroke in strokes:
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(stroke, axis=0), axis=1))]
        t = np.linspace(0, arc[-1], SAMPLES)
        result.append(np.column_stack([np.interp(t, arc, axis) for axis in stroke.T]))
    return result


def frame(points):
    lo, hi = points.min(0), points.max(0)
    return lo, hi, max(float((hi - lo).max()), 1e-8)


def describe(strokes, *, skeleton=False):
    points = np.concatenate(strokes)
    lo, hi, scale = frame(points)
    midpoint = (lo + hi) / 2
    extent = np.maximum(hi - lo, 0.005 * scale) / scale
    normalized = (points - midpoint) / scale
    grid = (GRID - 0.5) * extent
    nearest = cKDTree(normalized).query(grid)[0]
    turn, angle, gap = None, None, None
    if not skeleton:
        headings, turns, lengths = [], [], []
        for stroke in strokes:
            delta = np.diff(stroke, axis=0)
            step = np.linalg.norm(delta, axis=1)
            keep = step > 1e-8
            dx, dy = delta[keep].T
            angles = np.arctan2(dy, dx)
            if len(angles):
                headings.extend(angles)
                lengths.extend(step[keep])
            if len(angles) > 1:
                turns.append(float(np.abs(np.diff(np.unwrap(angles))).mean()))
        if headings:
            angle = np.average(
                [np.cos(2 * np.array(headings)), np.sin(2 * np.array(headings))],
                axis=1,
                weights=lengths,
            )
        if turns:
            turn = float(np.mean(turns))
        if len(strokes) > 1:
            nearest_strokes = [
                cKDTree(b).query(a)[0].min() / scale
                for a, b in combinations(strokes, 2)
            ]
            gap = float(np.mean(nearest_strokes))
    return {
        "points": normalized,
        "turn": turn,
        "angle": angle,
        "aspect": float(np.log(extent[0] / extent[1])),
        "centroid": normalized.mean(0),
        "whitespace": float(np.percentile(nearest, 75)),
        "stroke_gap": gap,
    }


def errors(actual, target):
    p, q = actual["points"], target["points"]
    return {
        "chamfer": float(
            (cKDTree(p).query(q)[0].mean() + cKDTree(q).query(p)[0].mean()) * 40
        ),
        **{
            name + "_error": float(np.linalg.norm(actual[name] - target[name]))
            if actual[name] is not None and target[name] is not None
            else None
            for name in FEATURES
        },
    }


def measurements(features):
    return {
        name: value.tolist()
        if isinstance(value := features[name], np.ndarray)
        else value
        for name in FEATURES
    }
