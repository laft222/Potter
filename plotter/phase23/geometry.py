"""Online stroke conversion, correspondence, and plotting diagnostics."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from ..geometry import CELL, arc_samples
from ..phase12.curves import encode_pairs, quality_signature, valid_variant, warp_glyph
from ..phase13.letter import curve_bounds
from ..stroke_metrics import (
    chamfer,
    curve_length,
    discrete_frechet,
    self_crossings,
    turning,
)


def polyline(points, *, smooth=False):
    """Exact linear Béziers or interpolating cubic Hermite spans."""
    p = np.asarray(points, dtype=float)
    p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]
    if len(p) == 1:
        p = np.vstack((p[0] + [-0.08, 0], p[0] + [0.08, 0]))
    delta = np.diff(p, axis=0)
    if smooth:
        steps = np.linalg.norm(delta, axis=1)
        direction = delta / steps[:, None]
        tangent = np.vstack(
            (direction[0], (direction[:-1] + direction[1:]) / 2, direction[-1])
        )
        # Keep corners and reversals bounded; the pen positions stay fixed.
        start, end = tangent[:-1] * steps[:, None], tangent[1:] * steps[:, None]
    else:
        start = end = delta
    return np.stack((p[:-1], p[:-1] + start / 3, p[1:] - end / 3, p[1:]), axis=1)


def decode(tokens, reference):
    raw = np.asarray(tokens, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 5 or not np.isfinite(raw).all():
        raise ValueError("Expected finite SDT XY deltas and three pen-state columns")
    if not np.all(np.isin(raw[:, 2:], (0, 1))) or not np.all(
        raw[:, 2:].sum(axis=1) == 1
    ):
        raise ValueError("Expected one active SDT pen state per token")
    eos = np.flatnonzero(raw[:, 4])
    data = raw[: eos[0]] if len(eos) else raw
    if not len(data):
        return [], {"eos": bool(len(eos)), "dot_repairs": 0}
    positions = data[:, :2].cumsum(axis=0)
    strokes = [p for p in np.split(positions, np.flatnonzero(data[:, 3]) + 1) if len(p)]
    # Place the SDT output using only the neutral reference cell. Keep its aspect ratio.
    center = (positions.min(0) + positions.max(0)) / 2
    box = curve_bounds(reference)
    scale = np.ptp(box, axis=0).max() / max(np.ptp(positions, axis=0).max(), 1e-6)
    xy = [(p - center) * scale + box.mean(axis=0) for p in strokes]
    diagnostics = {
        "eos": bool(len(eos)),
        "dot_repairs": sum(len(np.unique(p, axis=0)) == 1 for p in xy),
        "pen_contact_points": len(data),
        "start_origin": "first accumulated SDT delta; synthetic SOS excluded",
        "mapped_polylines": [p.tolist() for p in xy],
    }
    return [polyline(p) for p in xy], diagnostics


def normalized(curves):
    box = curve_bounds(curves)
    factor = 88 / max(float(np.ptp(box, axis=0).max()), 0.1)
    return [(p - box.mean(axis=0)) * factor + CELL / 2 for p in curves]


def stroke_match(a, b):
    points = [arc_samples(c, 20) for c in a]
    target = [arc_samples(c, 20) for c in b]
    distances = [[cdist(p, q) for q in target] for p in points]
    costs = np.array([[chamfer(d) for d in row] for row in distances])
    i, j = linear_sum_assignment(costs)
    aligned = []
    for p, q in zip(i, j, strict=True):
        d = distances[p][q]
        reverse = d[0, -1] + d[-1, 0] + 0.25 < d[0, 0] + d[-1, -1]
        aligned.append((int(p), int(q), bool(reverse), d[:, ::-1] if reverse else d))
    return points, target, aligned


def glyph_cloud(curves):
    return np.concatenate(
        [arc_samples(c, max(2, int(curve_length(c) / 1.5) + 1)) for c in curves]
    )


def score(predicted, target):
    if not predicted:
        return {"missing_output": 1, "stroke_count_error": len(target)}
    a, b = normalized(predicted), normalized(target)
    points, targets, matching = stroke_match(a, b)
    order = sum(i == j and not reverse for i, j, reverse, _ in matching)
    comparable = len(a) == len(b) == order
    details = [d for _, _, _, d in matching]

    def corners(items):
        return sum(np.count_nonzero(np.abs(turning(p)[0]) > 1.05) for p in items)

    return {
        "missing_output": 0,
        "glyph_chamfer": chamfer(cdist(glyph_cloud(a), glyph_cloud(b))),
        "cell_chamfer": chamfer(cdist(glyph_cloud(predicted), glyph_cloud(target))),
        "matched_chamfer": float(np.mean([chamfer(d) for d in details])),
        "matched_frechet": float(np.mean([discrete_frechet(d) for d in details])),
        "ordered_stroke_chamfer": float(np.mean([chamfer(d) for d in details]))
        if comparable
        else None,
        "ordered_stroke_frechet": float(np.mean([discrete_frechet(d) for d in details]))
        if comparable
        else None,
        "stroke_count_error": abs(len(predicted) - len(target)),
        "stroke_count_match": int(len(predicted) == len(target)),
        "ordered_comparable": int(comparable),
        "stroke_order_agreement": order / max(len(predicted), len(target)),
        "reversed_matches": sum(reverse for _, _, reverse, _ in matching),
        "unpaired_strokes": abs(len(a) - len(b)),
        "sharp_turns": int(corners(points)),
        "reference_sharp_turns": int(corners(targets)),
        "self_crossings": int(sum(self_crossings(p) for p in points)),
        "start_error_matched": float(np.mean([d[0, 0] for d in details])),
        "end_error_matched": float(np.mean([d[-1, -1] for d in details])),
    }


def approximate(lines, exact):
    smooth = [polyline(p, smooth=True) for p in lines]
    latencies = []
    for a, b in zip(exact, smooth, strict=True):
        first, second = arc_samples(a, 100), arc_samples(b, 100)
        d = cdist(first, second)
        latencies.append([chamfer(d), max(d.min(0).max(), d.min(1).max())])
    mean, worst = np.asarray(latencies).T
    return smooth, {
        "smooth_chamfer": float(mean.mean()),
        "smooth_hausdorff_max": float(worst.max()),
    }


def blend(glyph, baseline, coarse_params, generated, strength=0.30):
    """Use SDT shape only for one-to-one, directionally consistent pen trajectories."""
    if len(generated) != len(baseline):
        return baseline, "count"
    _, _, matching = stroke_match(baseline, generated)
    if any(i != j or reverse for i, j, reverse, _ in matching):
        return baseline, "order"
    if any(chamfer(d) > 13 for _, _, _, d in matching):
        return baseline, "distance"
    g, local = coarse_params
    new_g, new_local = encode_pairs(glyph, generated)
    candidate = warp_glyph(
        glyph,
        g * (1 - strength) + new_g * strength,
        local * (1 - strength) + new_local * strength,
    )
    if not valid_variant(quality_signature(baseline), quality_signature(candidate)):
        return baseline, "guard"
    return candidate, "accepted"
