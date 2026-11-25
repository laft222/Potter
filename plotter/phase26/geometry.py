"""Repair accidental Bézier tangent seams while preserving structural turns."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from ..geometry import arc_samples, proper_crossings
from ..phase25.common import bounds


@dataclass
class Seams:
    indices: np.ndarray
    angle: np.ndarray
    progress: np.ndarray


def seams(curve):
    incoming = curve[:-1, 3] - curve[:-1, 2]
    outgoing = curve[1:, 1] - curve[1:, 0]
    denom = np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1)
    i = np.flatnonzero(denom > 1e-8)
    if not len(i):
        return Seams(i, np.empty(0), np.empty(0))
    cos = np.einsum("ij,ij->i", incoming[i], outgoing[i]) / denom[i]
    # Mean of chord and control-polygon lengths gives a stable progress coordinate.
    length = (
        np.linalg.norm(curve[:, 3] - curve[:, 0], axis=1)
        + np.linalg.norm(np.diff(curve, axis=1), axis=2).sum(axis=1)
    ) / 2
    return Seams(
        i,
        np.degrees(np.arccos(np.clip(cos, -1, 1))),
        np.cumsum(length)[i] / max(length.sum(), 0.001),
    )


def eligible_seams(curve, reference):
    current = seams(curve)
    natural = seams(reference)
    corners = natural.progress[natural.angle >= 23.0]
    # Each segment may be subdivided by the deformation model. Compare on arc progress.
    protected = np.any(abs(current.progress[:, None] - corners) <= 0.09, axis=1)
    good = (~protected) & (current.angle < 52.0)
    return current.indices[good], current.angle[good]


def scaled_direction(vector, toward, blend):
    length = np.linalg.norm(vector)
    direction = (1 - blend) * vector / length + blend * toward
    return length * direction / np.linalg.norm(direction)


def repair_stroke(curve, reference, threshold, strength):
    idx, angle = eligible_seams(curve, reference)
    out = curve.copy()
    for i, bend in zip(idx, angle, strict=True):
        if bend <= threshold:
            continue
        left = curve[i, 3] - curve[i, 2]
        right = curve[i + 1, 1] - curve[i + 1, 0]
        u, v = left / np.linalg.norm(left), right / np.linalg.norm(right)
        mean = u + v
        mean /= np.linalg.norm(mean)
        blend = strength * np.clip((bend - threshold) / 12.0, 0.15, 0.82)
        a = scaled_direction(left, mean, blend) - left
        b = scaled_direction(right, mean, blend) - right
        # Bound the interaction with ends, complex components and tight channels.
        limit = min(
            1.65,
            0.19
            * np.linalg.norm(curve[i : i + 2, 3] - curve[i : i + 2, 0], axis=1).min(),
        )
        gain = min(1.0, limit / max(np.linalg.norm(a), np.linalg.norm(b), 0.001))
        out[i, 2] -= gain * a
        out[i + 1, 1] += gain * b
    return out


def intersections(a, b):
    lo_a, hi_a = bounds(a)
    lo_b, hi_b = bounds(b)
    if np.any(hi_a < lo_b) or np.any(hi_b < lo_a):
        return 0
    return len(proper_crossings(a, b)[0])


def self_count(points):
    matches = proper_crossings(points, points)[0]
    i, j = matches.T
    closed = np.linalg.norm(points[0] - points[-1]) < 0.1
    return np.count_nonzero((j - i > 1) & ~(closed & (i == 0) & (j == len(points) - 2)))


def topology_ok(original, changed, neighbors):
    if self_count(original) != self_count(changed):
        return False
    for other in neighbors:
        if intersections(original, other) != intersections(changed, other):
            return False
        old, new = cdist(original, other).min(), cdist(changed, other).min()
        if old < 2.5 < new or new < min(old, 2.0) - 0.8:
            return False
    return True


def repair_glyph(paths, reference, threshold, strength, mark_start=None):
    modified = paths.copy()
    samples = None
    changed, rejected = 0, 0
    for i, (curve, ref) in enumerate(zip(paths, reference, strict=True)):
        if mark_start is not None and i >= mark_start:
            continue
        proposal = repair_stroke(curve, ref, threshold, strength)
        if np.array_equal(curve, proposal):
            continue
        if samples is None:
            samples = [arc_samples(c, 44) for c in paths]
        estimate = arc_samples(proposal, 44)
        if topology_ok(
            samples[i], estimate, [p for j, p in enumerate(samples) if i != j]
        ):
            modified[i] = proposal
            samples[i] = estimate
            changed += 1
        else:
            rejected += 1
    return modified, changed, rejected
