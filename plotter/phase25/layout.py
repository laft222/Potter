"""Fit optical spacing and document rhythm from preserved Phase 2.4 scan positions."""

from itertools import pairwise

import numpy as np

from .common import bounds, category

CATEGORIES = ("kanji", "hiragana", "katakana", "small", "digit", "latin", "punct")
STRIP = 2.5


def spacing_measurement(left, right, axis=0, *, strip=STRIP):
    """Optical and tightest spacing, plus the strip nearest its lower quartile."""
    cross = 1 - axis
    lo = max(float(left[:, cross].min()), float(right[:, cross].min()))
    hi = min(float(left[:, cross].max()), float(right[:, cross].max()))
    sections = []
    for y in np.arange(np.floor(lo / strip) * strip, hi + strip / 2, strip):
        a = left[np.abs(left[:, cross] - y) <= strip * 0.67, axis]
        b = right[np.abs(right[:, cross] - y) <= strip * 0.67, axis]
        if len(a) and len(b):
            sections.append((float(a.max()), float(b.min()), float(y)))
    if not sections:
        left_edge = left[left[:, axis].argmax()]
        right_edge = right[right[:, axis].argmin()]
        box_gap = float(right_edge[axis] - left_edge[axis])
        return box_gap, box_gap, 0, [left_edge.tolist(), right_edge.tolist()]
    gaps = np.array([b - a for a, b, y in sections])
    optical = float(np.quantile(gaps, 0.25))
    a, b, y = sections[np.argmin(abs(gaps - optical))]
    guide = [[a, y], [b, y]] if axis == 0 else [[y, a], [y, b]]
    return optical, float(gaps.min()), len(gaps), guide


def optical_distance(left, right, axis=0, *, strip=STRIP):
    return spacing_measurement(left, right, axis, strip=strip)[:3]


def pair_features(c1, c2, width1, width2):
    return np.r_[
        1.0,
        width1 - 0.7,
        width2 - 0.7,
        [float(category(c1) == kind) for kind in CATEGORIES],
        [float(category(c2) == kind) for kind in CATEGORIES],
        float(category(c1) == category(c2)),
    ]


def median(values, default=None):
    return float(np.median(values)) if len(values) else default


def page_observations(mask, page, regions):
    """Extract source statistics with positions and actual sampled ink, including punctuation."""
    by_id = {r["index"]: r for r in regions}
    source = {}
    usable = []
    for i, row in enumerate(page["regions"]):
        fit = by_id.get(i, {})
        c = fit.get("character", row["character"])
        if row["segmentation_confidence"] < 0.30 or fit.get("state") == "excluded":
            continue
        if fit.get("state") == "low_confidence" and fit.get("confidence", 0) < 0.145:
            continue
        x0, y0, x1, y1 = fit.get("box", row["box"])
        yy, xx = np.nonzero(mask[y0:y1, x0:x1])
        if len(xx) < 8:
            continue
        points = np.column_stack((xx + x0, yy + y0))
        # Keep full edge statistics after deterministic thinning of dense regions.
        if len(points) > 8000:
            points = points[:: int(np.ceil(len(points) / 8000))]
        box = bounds(points)
        source[i] = points
        usable.append({"index": i, "line": row["line"], "c": c, "box": box})
    heights = [
        np.ptp(r["box"], axis=0)[1] for r in usable if category(r["c"]) == "kanji"
    ]
    em = median(heights, 32.0)
    if em < 5:
        raise ValueError("Not enough legible kanji ink for a layout reference")
    groups = {k: [] for k in CATEGORIES}
    density = {k: [] for k in CATEGORIES}
    ink_spaces = []
    pairs = []
    indents = []
    ends = []
    line_mids = []
    slopes = []
    height_pairs = []
    baseline_residual = []
    line_sequences = []
    for ln in sorted({r["line"] for r in usable}):
        items = [r for r in usable if r["line"] == ln]
        coords = np.array([r["box"].mean(0) for r in items])
        extents = np.array([np.ptp(r["box"], axis=0) for r in items])
        for idx, r in enumerate(items):
            kind = category(r["c"])
            groups[kind].append(extents[idx, 1] / em)
            density[kind].append(
                len(source[r["index"]]) / max(np.prod(extents[idx]), 1.0)
            )
        if len(items) < 3:
            continue
        ux = (coords[:, 0] - coords[0, 0]) / em
        uy = coords[:, 1] / em
        slope, bias = np.polyfit(ux, uy, 1)
        drift = uy - slope * ux - bias
        slopes.append(slope)
        baseline_residual.extend(drift.tolist())
        center = coords[:, 1].mean() / em
        line_mids.append(center)
        indents.append(items[0]["box"][0, 0] / em)
        ends.append(items[-1]["box"][1, 0] / em)
        line_sequences.append([r["c"] for r in items])
        for n, (a, b) in enumerate(pairwise(items)):
            if b["index"] - a["index"] != 1:
                continue
            sep, minimum, strips = optical_distance(
                source[a["index"]] * 80 / em, source[b["index"]] * 80 / em
            )
            if strips < 3 or not -5 < sep < 67:
                continue
            ink_spaces.append(sep)
            pairs.append(
                {
                    "c1": a["c"],
                    "c2": b["c"],
                    "widths": (extents[n : n + 2, 0] / em).tolist(),
                    "gap": sep,
                    "tightest": minimum,
                    "line": int(ln),
                    "advance": float((coords[n + 1, 0] - coords[n, 0]) * 80 / em),
                    "bounds_gap": float((b["box"][0, 0] - a["box"][1, 0]) * 80 / em),
                }
            )
            height_pairs.append(
                (
                    extents[n, 1] / em,
                    extents[n + 1, 1] / em,
                    category(a["c"]),
                    category(b["c"]),
                )
            )
    script = {key: median(h) for key, h in groups.items()}
    residuals = np.array(
        [(a - script[k], b - script[m]) for a, b, k, m in height_pairs]
    ).reshape(-1, 2)
    rho = 0.0
    if len(residuals) >= 6 and min(residuals.std(axis=0)) > 1e-5:
        rho = float(
            np.corrcoef(residuals.T)[0, 1] * len(residuals) / (len(residuals) + 14.0)
        )
    relative_starts = np.array(indents) - min(indents) if indents else []
    return {
        "pairs": pairs,
        "measurements": {
            "kanji_ink_height_px": em,
            "count": len(usable),
            "source_coordinate_system": "affine-deskewed image, raw polygons retained in Phase 2.4",
            "script_ink_height": script,
            "ink_density": {k: median(v) for k, v in density.items()},
            "script_counts": {k: len(v) for k, v in groups.items()},
            "median_optical_gap": median(ink_spaces),
            "median_advance": median([p["advance"] for p in pairs]),
            "slope": median(slopes, 0.0),
            "line_pitch": median(np.diff(line_mids) * 80),
            "indent": median(relative_starts) * 80
            if len(relative_starts) > 1
            else None,
            "ragged_width_extent": float(np.ptp(np.array(ends) - indents) * 80)
            if len(ends) > 1
            else None,
            "line_sequences": line_sequences,
            "baseline_residual_std": float(np.std(baseline_residual))
            if baseline_residual
            else None,
            "neighbor_height_rho": float(np.clip(rho, -0.55, 0.55)),
            "pair_count": len(pairs),
        },
    }


def fit_gap(pairs, regularization=6.0):
    if not pairs:
        return None
    matrix = np.stack([pair_features(r["c1"], r["c2"], *r["widths"]) for r in pairs])
    y = np.array([r["gap"] for r in pairs])
    cap = np.eye(matrix.shape[1]) * regularization
    cap[0, 0] = 0.01
    return np.linalg.solve(matrix.T @ matrix + cap, matrix.T @ y).tolist()


def predict_gap(coeff, c1, c2, widths):
    return float(np.clip(pair_features(c1, c2, *widths) @ coeff, 3.4, 52.0))


def calibrated_gap(pairs, writer_pairs=()):
    """Anchor the robust writer intercept; shrink pair features with limited observations."""
    candidate = np.array(fit_gap(pairs, 8.0))
    median_global = float(np.median([r["gap"] for r in pairs]))
    fraction = len(writer_pairs) / (10 + len(writer_pairs))
    median_writer = median([r["gap"] for r in writer_pairs], median_global)
    target = (1 - fraction) * median_global + fraction * median_writer
    delta = candidate * 0.35
    rows = writer_pairs or pairs
    mean_shape = np.median(
        [pair_features(r["c1"], r["c2"], *r["widths"]) @ delta for r in rows]
    )
    delta[0] += target - mean_shape
    return delta.tolist()
