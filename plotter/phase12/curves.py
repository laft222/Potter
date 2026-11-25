"""Cubic displacement fields and geometry constraints shared by fitting and generation."""

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import lstsq

from ..geometry import arc_samples, evaluate, global_design, glyph_transform
from ..stroke_metrics import curve_length, curve_quality, pair_geometry

KNOTS = np.linspace(0, 1, 6)
LOCAL_SIZE = len(KNOTS) * 2
LABEL_SIZE = 6 + LOCAL_SIZE
_FIELD = CubicSpline(KNOTS, np.eye(len(KNOTS)), axis=0, bc_type="natural")


def field_basis(t):
    return _FIELD(t)


@lru_cache(maxsize=32)
def stroke_breaks(segments):
    # Splitting on both sets of knots preserves each polynomial exactly.
    return np.unique(np.round(np.r_[np.linspace(0, 1, segments+1), KNOTS], 12))


def bezier_derivative(cubics, t, parts):
    v = np.clip(t * len(cubics) - parts, 0, 1)
    polynomial = np.stack(((1-v)**2, 2*v*(1-v), v**2), axis=-1)
    differences = 3*len(cubics)*np.diff(cubics[parts], axis=1)
    return np.einsum("ij,ijk->ik", polynomial, differences)


def warp_stroke(cubics, global_params, local):
    reference = glyph_transform(cubics, global_params)
    knots = stroke_breaks(len(cubics))
    left, right = knots[:-1], knots[1:]
    parts = np.minimum((((left + right)/2) * len(cubics)).astype(int), len(cubics)-1)
    offsets = np.asarray(local).reshape(len(KNOTS), 2)
    values = evaluate(reference, knots) + _FIELD(knots) @ offsets
    first = bezier_derivative(reference, left, parts) + _FIELD(left, 1) @ offsets
    last = bezier_derivative(reference, right, parts) + _FIELD(right, 1) @ offsets
    step = (right-left)[:, None]/3
    return np.stack((values[:-1], values[:-1]+step*first, values[1:]-step*last, values[1:]), axis=1)


def warp_glyph(glyph, global_params, local_params):
    return [warp_stroke(s.cubics, global_params, v) for s, v in zip(glyph.strokes, local_params)]


def arc_position(cubics, t):
    grid = np.unique(np.r_[np.linspace(0., 1., max(120, len(cubics)*14)), t])
    points = evaluate(cubics, grid)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.interp(t, grid, length) / max(1e-6, length[-1])


def arc_interpolate(points, fractions):
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if length[-1] < 1e-6:
        raise ValueError("An observed stroke has zero length")
    return np.column_stack([np.interp(fractions*length[-1], length, points[:, i]) for i in range(2)])


def encode_pairs(glyph, target, *, aligned=False, global_params=None):
    """Fit global affine and local offsets after matching ordered curve progress."""
    if len(target) != len(glyph.strokes):
        raise ValueError(f"Stroke count differs from KanjiVG for {glyph.character}")
    t = np.linspace(0, 1, 48)
    ref = [evaluate(stroke.cubics, t) for stroke in glyph.strokes]
    pairs = [
        (evaluate(curve, t) if aligned else
         arc_interpolate(arc_samples(curve, 160), arc_position(stroke.cubics, t)))
        for curve, stroke in zip(target, glyph.strokes)
    ]
    if global_params is None:
        matrix = global_design(np.concatenate(ref)).reshape(-1, 6)
        offsets = (np.concatenate(pairs) - np.concatenate(ref)).ravel()
        regularizer = np.diag([.22, .22, .80, .80, 1.15, 1.15])
        global_params = lstsq(np.vstack((matrix, regularizer)), np.r_[offsets, np.zeros(6)])[0]
    basis = field_basis(t)
    # Penalize only spline acceleration, preserving displacements and endpoint drift.
    reg = np.diff(np.eye(len(KNOTS)), n=2, axis=0)*.24
    design = np.vstack((basis, reg))
    local = []
    for points, matched in zip(ref, pairs):
        delta = matched - glyph_transform(points, global_params)
        local.append(lstsq(design, np.vstack((delta, np.zeros((len(reg), 2)))))[0].ravel())
    return np.asarray(global_params), np.asarray(local)


def correct_connections(glyph, global_params, local_params):
    """Make a small joint translation when related anchors drift independently."""
    related = [r for r in glyph.relationships if r.kind in {"crossing", "connection"}]
    if not related:
        return local_params.copy()
    n = len(glyph.strokes)
    basis = np.eye(n)
    rows = list(basis)
    values = [np.zeros(2) for _ in range(n)]
    for relation in related:
        a, b = relation.first, relation.second
        ta, tb = relation.t_first, relation.t_second
        gap = (_FIELD(ta) @ local_params[a].reshape(-1, 2)
               - _FIELD(tb) @ local_params[b].reshape(-1, 2))
        weight = .48 if relation.kind == "crossing" else .36
        rows.append(weight * (basis[a] - basis[b]))
        values.append(-weight * gap)
    correction = lstsq(np.array(rows), np.array(values))[0]
    return local_params + np.repeat(correction[:, None, :], len(KNOTS), axis=1).reshape(n, LOCAL_SIZE)


def quality_signature(curves):
    points = [arc_samples(curve, 48) for curve in curves]
    lengths = np.array([curve_length(c) for c in curves])
    details = [curve_quality(curve, samples, length) for curve, samples, length in zip(curves, points, lengths)]
    pair = {}
    for i, p in enumerate(points):
        for j in range(i+1, len(points)):
            geometry = pair_geometry(p, points[j])
            pair[i, j] = (len(geometry[1]), geometry[2] is not None)
    return {
        "lengths": lengths,
        "crossings": {key: value[0] for key, value in pair.items()},
        "connections": {key: value[1] for key, value in pair.items()},
        "self_crossings": [v["self_crossings"] for v in details],
        "sharp_turns": [v["sharp_turns"] for v in details],
        "turn_reversals": [v["turn_reversals"] for v in details],
        "outside": max(v["cell_outside_fraction"] for v in details),
        "seam_gap": max(v["seam_gap_max"] for v in details),
    }


def new_quality_issues(before, after):
    return {
        "changed_crossings": sum(x != after["crossings"][pair] for pair, x in before["crossings"].items()),
        "lost_connections": sum(x and not after["connections"][pair] for pair, x in before["connections"].items()),
        "changed_self_crossings": sum(before_value != after_value for before_value, after_value in
                                      zip(before["self_crossings"], after["self_crossings"])),
        "added_sharp_turns": sum(max(0, after_value - before_value) for before_value, after_value in
                                 zip(before["sharp_turns"], after["sharp_turns"])),
        "added_reversals": sum(max(0, after_value - before_value) for before_value, after_value in
                               zip(before["turn_reversals"], after["turn_reversals"])),
    }


def valid_variant(baseline, candidate):
    issues = new_quality_issues(baseline, candidate)
    ratios = candidate["lengths"] / np.maximum(baseline["lengths"], .1)
    return (
        sum(issues.values()) == 0
        and ratios.min() >= .77 and ratios.max() <= 1.27
        and candidate["outside"] <= baseline["outside"]
        and candidate["seam_gap"] < 1e-6
    )
