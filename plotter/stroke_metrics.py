"""Ordered, width-independent comparisons in the KanjiVG writing cell."""

from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .geometry import CELL, arc_samples, evaluate, proper_crossings, sample_times

DEFAULT_SAMPLES = 48
CONNECTION_RADIUS = 3.0


def average(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def mean_metrics(rows):
    keys = dict.fromkeys(key for row in rows for key in row)
    return {key: average(row.get(key) for row in rows) for key in keys}


def chamfer(distances):
    return float(.5 * (distances.min(axis=0).mean() + distances.min(axis=1).mean()))


def discrete_frechet(distances):
    """Eiter–Mannila discrete Fréchet recurrence with linear working space."""
    previous = [float("inf")] * (distances.shape[1] + 1)
    previous[0] = 0.
    for distances_row in distances.tolist():
        current = [float("inf")]
        for j, distance in enumerate(distances_row):
            current.append(max(distance, min(previous[j], previous[j + 1], current[j])))
        previous = current
    return previous[-1]


def angle_error(a, b):
    denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    valid = denominator > 1e-8
    if not np.any(valid):
        return None
    cosines = np.sum(a*b, axis=-1)[valid] / denominator[valid]
    return float(np.degrees(np.arccos(np.clip(cosines, -1, 1))).mean())


def turning(points):
    delta = np.diff(points, axis=0)
    steps = np.linalg.norm(delta, axis=1)
    headings = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    angles = np.diff(headings)
    curvature = angles / np.maximum((steps[:-1] + steps[1:]) * .5, .2)
    return angles, curvature


def self_crossings(points):
    crossings, _, _ = proper_crossings(points, points)
    a, b = crossings.T
    adjacent = b - a <= 1
    if np.linalg.norm(points[0] - points[-1]) < .1:
        adjacent |= (a == 0) & (b == len(points) - 2)
    return int(np.count_nonzero(~adjacent))


def sample_curve(curve, samples=DEFAULT_SAMPLES):
    if curve.ndim != 3 or curve.shape[1:] != (4, 2) or not len(curve) or not np.isfinite(curve).all():
        raise ValueError("A stroke requires finite, nonempty cubic Bézier segments")
    return arc_samples(curve, samples)


def curve_length(curve):
    sampled = evaluate(curve, sample_times(curve, .35))
    return float(np.linalg.norm(np.diff(sampled, axis=0), axis=1).sum())


def curve_quality(curve, points, length):
    angles, _ = turning(points)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    valid_turn = (steps[1:] > 1e-6) & (steps[:-1] > 1e-6)
    significant = angles[(np.abs(angles) >= np.radians(9)) & valid_turn]
    seams = np.linalg.norm(curve[:-1, 3] - curve[1:, 0], axis=1)
    incoming = curve[:-1, 3] - curve[:-1, 2]
    outgoing = curve[1:, 1] - curve[1:, 0]
    return {
        "seam_gap_max": float(seams.max(initial=0)),
        "seam_angle_error_deg": angle_error(incoming, outgoing),
        "sharp_turns": int(np.count_nonzero((np.abs(angles) > np.radians(60)) & valid_turn)),
        "turn_reversals": int(np.count_nonzero(np.diff(np.sign(significant)))),
        "self_crossings": self_crossings(points),
        "degenerate_stroke": int(length <= .2),
        "cell_outside_fraction": float(np.mean(np.any((points < 0) | (points > CELL), axis=1))),
    }


def compare_stroke(predicted, target, a, b):
    distances = cdist(a, b)
    length_a, length_b = curve_length(predicted), curve_length(target)
    chord_a = a[-1] - a[0]
    chord_b = b[-1] - b[0]
    _, curvature_a = turning(a)
    _, curvature_b = turning(b)
    quality_a = curve_quality(predicted, a, length_a)
    quality_b = curve_quality(target, b, length_b)
    ratio = length_a / length_b if length_b > .2 else None
    return {
        "arc_mean_distance": float(np.diag(distances).mean()),
        "stroke_chamfer": chamfer(distances),
        "frechet": discrete_frechet(distances),
        "start_error": float(distances[0, 0]),
        "end_error": float(distances[-1, -1]),
        "length_error": abs(length_a - length_b),
        "relative_length_error": abs(ratio - 1) if ratio is not None else None,
        "length_ratio": ratio,
        "abnormal_length": int(ratio is not None and not .5 <= ratio <= 2),
        "heading_error_deg": angle_error(chord_a[None], chord_b[None])
        if min(np.linalg.norm(chord_a), np.linalg.norm(chord_b)) >= 1 else None,
        "tangent_error_deg": angle_error(np.gradient(a, axis=0), np.gradient(b, axis=0)),
        "curvature_mae": float(np.abs(curvature_a - curvature_b).mean()),
        **quality_a,
        "added_self_crossings": max(0, quality_a["self_crossings"] - quality_b["self_crossings"]),
        "missing_self_crossings": max(0, quality_b["self_crossings"] - quality_a["self_crossings"]),
    }


def pair_geometry(a, b):
    distances = cdist(a, b)
    segment_pairs, t, u = proper_crossings(a, b)
    intersections = []
    for i, j in segment_pairs:
        # Endpoint contacts are evaluated separately from transverse crossings.
        if (1e-7 < i + t[i, j] < len(a) - 1 - 1e-7
                and 1e-7 < j + u[i, j] < len(b) - 1 - 1e-7):
            intersections.append(a[i] + t[i, j] * (a[i + 1] - a[i]))
    endpoints = distances.copy()
    endpoints[1:-1, 1:-1] = np.inf
    i, j = np.unravel_index(endpoints.argmin(), endpoints.shape)
    connection = (a[i] + b[j]) / 2 if endpoints[i, j] <= CONNECTION_RADIUS else None
    return float(distances.min()), intersections, connection


def structure_errors(points, targets):
    center = np.array([p.mean(axis=0) for p in points])
    target_center = np.array([p.mean(axis=0) for p in targets])
    relative, gaps, crosses, connections, details = [], [], [], [], []
    new_crosses = missing_crosses = new_connections = missing_connections = 0
    for i, j in combinations(range(len(points)), 2):
        dist, crossing, connection = pair_geometry(points[i], points[j])
        target_dist, target_crossing, target_connection = pair_geometry(targets[i], targets[j])
        gap_error = abs(dist - target_dist)
        relative_error = float(np.linalg.norm((center[i] - center[j]) - (target_center[i] - target_center[j])))
        relative.append(relative_error)
        gaps.append(gap_error)
        delta = len(crossing) - len(target_crossing)
        new_crosses += max(0, delta)
        missing_crosses += max(0, -delta)
        crossing_error = None
        if crossing and target_crossing:
            distances = cdist(crossing, target_crossing)
            match = distances[linear_sum_assignment(distances)]
            crossing_error = float(match.mean())
            crosses.extend(match)
        connection_error = None
        if connection is not None and target_connection is not None:
            connection_error = float(np.linalg.norm(connection - target_connection))
            connections.append(connection_error)
        new = int(connection is not None and target_connection is None)
        missing = int(connection is None and target_connection is not None)
        new_connections += new
        missing_connections += missing
        details.append({
            "strokes": [i + 1, j + 1], "relative_position_error": relative_error,
            "interstroke_distance_error": gap_error, "crossing_position_error": crossing_error,
            "connection_position_error": connection_error, "new_crossings": max(0, delta),
            "missing_crossings": max(0, -delta), "new_connections": new, "missing_connections": missing,
        })
    spread = np.ptp(np.concatenate(points), axis=0)
    target_spread = np.ptp(np.concatenate(targets), axis=0)
    log_aspect = np.log((spread[0]+1)/(spread[1]+1))
    log_target_aspect = np.log((target_spread[0]+1)/(target_spread[1]+1))
    return {
        "relative_position_error": average(relative), "interstroke_distance_error": average(gaps),
        "crossing_position_error": average(crosses), "connection_position_error": average(connections),
        "new_crossings": new_crosses, "missing_crossings": missing_crosses,
        "new_connections": new_connections, "missing_connections": missing_connections,
        "centroid_error": float(np.linalg.norm((center - target_center).mean(axis=0))),
        "log_aspect_error": float(abs(log_aspect - log_target_aspect)),
    }, details


def normalized_shape(points):
    merged = np.concatenate(points)
    centroid = merged.mean(axis=0)
    scale = max(float(np.sqrt(np.mean(np.sum((merged - centroid)**2, axis=1)))), .2)
    return [(p-centroid)/scale for p in points]


def compare_curves(predicted, target, samples=DEFAULT_SAMPLES):
    if not len(target) or len(predicted) != len(target):
        raise ValueError("Comparison requires the same nonzero number of ordered strokes")
    points = [sample_curve(curve, samples) for curve in predicted]
    targets = [sample_curve(curve, samples) for curve in target]
    per_stroke = [compare_stroke(first, second, a, b)
                  for first, second, a, b in zip(predicted, target, points, targets)]
    result = mean_metrics(per_stroke)
    structure, per_pair = structure_errors(points, targets)
    result.update(structure)
    result["glyph_chamfer"] = chamfer(cdist(np.concatenate(points), np.concatenate(targets)))
    result["normalized_shape_distance"] = average(
        np.linalg.norm(a-b, axis=1).mean() for a, b in zip(normalized_shape(points), normalized_shape(targets))
    )
    return result, per_stroke, per_pair
