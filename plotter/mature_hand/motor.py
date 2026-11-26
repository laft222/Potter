"""Shared pen habits and constrained, arc-length trajectory refinement."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from ..observed_hand.corpus import clean, resample

SAMPLES = 29


def length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def angles(path):
    d = np.diff(path, axis=0)
    return np.arctan2(d[:, 1], d[:, 0])


def turns(path):
    a = np.diff(angles(path))
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass(frozen=True)
class Gesture:
    kind: str
    direction: float
    chord: float
    frame: np.ndarray
    corners: tuple


def inspect(path):
    nodes = resample(path, SAMPLES)
    total = length(nodes)
    delta = nodes[-1] - nodes[0]
    chord = float(np.linalg.norm(delta))
    a = float(np.arctan2(delta[1], delta[0]))
    c, s = np.cos(a), np.sin(a)
    rotation = np.array([[c, -s], [s, c]])
    intrinsic = (nodes - nodes[0]) @ rotation / max(chord, 0.04)
    coarser = nodes[::2]
    k = turns(coarser)
    corner = tuple(int(i * 2 + 2) for i in np.flatnonzero(abs(k) > 0.80))
    if total < 0.055:
        kind = "dot"
    elif chord < 0.27 * total:
        kind = "loop"
    elif any(i >= 22 for i in corner) and not any(i < 20 for i in corner):
        kind = "hook"
    elif corner:
        kind = "corner"
    elif chord / total < 0.86 or np.max(abs(intrinsic[:, 1])) > 0.19:
        kind = "arc"
    elif abs(delta[1]) < 0.37 * abs(delta[0]):
        kind = "horizontal"
    elif abs(delta[0]) < 0.36 * abs(delta[1]):
        kind = "vertical"
    else:
        kind = "left-sweep" if delta[0] < 0 else "right-sweep"
    return Gesture(kind, a, chord, intrinsic, corner)


def direction_delta(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


@dataclass(frozen=True)
class Habit:
    direction: float
    examples: int
    path: np.ndarray


class Habits:
    def __init__(self, paths):
        grouped = defaultdict(list)
        for path in paths:
            gesture = inspect(path)
            if gesture.kind not in {"dot", "loop"}:
                grouped[gesture.kind].append(gesture)
        self.values = {}
        for name, members in grouped.items():
            # The representative is an actual recorded movement in chord coordinates.
            frames = np.stack([p.frame for p in members])
            central = np.median(frames, axis=0)
            score = np.abs(frames[:, 2:-2] - central[2:-2]).mean(axis=(1, 2))
            best = int(score.argmin())
            directions = np.array([p.direction for p in members])
            axis = members[best].direction
            facing = np.abs(direction_delta(directions, axis)) < np.pi / 3
            a = axis + float(np.median(direction_delta(directions[facing], axis)))
            self.values[name] = Habit(a, len(members), frames[best])

    def mismatch(self, paths):
        error = []
        for p in paths:
            g = inspect(p)
            h = self.values.get(g.kind)
            if h is None:
                continue
            shape = np.abs(g.frame[:, 1] - h.path[:, 1]).mean()
            difference = abs(direction_delta(g.direction, h.direction))
            if g.kind in {"vertical", "horizontal", "left-sweep", "right-sweep"}:
                shape += 0.20 * min(difference, 0.65)
            error.append(shape)
        return float(np.mean(error)) if error else 0.10

    def apply(self, paths):
        sampled = sample_glyph(paths)
        updated = []
        for i, p in enumerate(sampled):
            g = inspect(p)
            habit = self.values.get(g.kind)
            if not habit or habit.examples < 5:
                updated.append(p)
                continue
            anchors = contact_anchors(sampled, i)
            angle = 0.0
            if g.kind in {"vertical", "horizontal", "left-sweep", "right-sweep"}:
                angle = (
                    float(
                        np.clip(
                            direction_delta(habit.direction, g.direction), -0.09, 0.09
                        )
                    )
                    * 0.65
                )
            a = g.direction
            normal = np.array([-np.sin(a), np.cos(a)])
            sag = np.clip(habit.path[:, 1] - g.frame[:, 1], -0.10, 0.10) * g.chord
            taper = np.sin(np.linspace(0, np.pi, len(p))) ** 0.7
            bend = 0.23 if g.kind in {"arc", "corner", "hook"} else 0.38
            shape = p + taper[:, None] * sag[:, None] * normal * bend
            c, s = np.cos(angle), np.sin(angle)
            mid = (p[0] + p[-1]) / 2
            shape = (shape - mid) @ np.array([[c, s], [-s, c]]) + mid
            shape[anchors] = p[anchors]
            updated.append(p + np.clip(shape - p, -0.024, 0.024))
        return tuple(updated)


def sample_glyph(paths):
    return tuple(
        resample(p, SAMPLES) if len(clean(p)) > 1 else np.asarray(p, dtype=float)[:1]
        for p in paths
    )


def contact_anchors(paths, index):
    p = paths[index]
    others = [q for j, q in enumerate(paths) if j != index]
    return (
        cdist(p, np.concatenate(others)).min(1) < 0.040
        if others
        else np.zeros(len(p), dtype=bool)
    )


def trim_trace(path):
    """Discard a tiny terminal retrace only if it lies on the drawn stroke."""
    p = clean(path)
    if len(p) < 4:
        return p, False
    whole = length(p)
    if whole < 0.22:
        return p, False
    for i in range(len(p) - 3, max(0, len(p) - 8), -1):
        tail = p[i:]
        tail_len = length(tail)
        if not 0.005 < tail_len <= min(0.027, 0.09 * whole):
            continue
        backward, forward = p[-1] - p[i], p[i] - p[i - 1]
        threshold = -0.75 * np.linalg.norm(backward) * np.linalg.norm(forward)
        if float(backward @ forward) >= threshold:
            continue
        if cdist(resample(tail, 9), resample(p[: i + 1], 100)).min(1).max() <= 0.009:
            return p[: i + 1], True
    return p, False


def local_jerk(paths):
    values = [np.square(np.diff(p, n=3, axis=0)).sum() for p in paths if len(p) >= 5]
    return float(np.sum(values))


def exit_cost(path, target):
    if len(path) < 2 or target is None:
        return None
    p = resample(path, SAMPLES)
    heading, jump = p[-1] - p[-3], target - p[-1]
    norm = np.linalg.norm(heading) * np.linalg.norm(jump)
    if norm <= 1e-8:
        return None
    return 1.0 - float(np.clip(heading @ jump / norm, -1.0, 1.0))


def terminal_cost(paths):
    penalties = [
        loss for p, q in pairwise(paths) if (loss := exit_cost(p, q[0])) is not None
    ]
    return float(np.mean(penalties)) if penalties else None


@lru_cache(maxsize=8)
def difference_matrices(n):
    identity = np.eye(n)
    return identity, np.diff(identity, axis=0), np.diff(identity, n=3, axis=0)


def trajectory(path, fixed, *, effort=1.0, exit_toward=None):
    """Solve a sequence of constrained quadratic displacement/effort objectives."""
    if len(path) < 6 or length(path) < 0.080 or not effort:
        return path.copy(), 0
    ident, velocity, jerk = difference_matrices(len(path))
    fixed = fixed.copy()
    fixed[[0, -1]] = True
    for i in inspect(path).corners:
        fixed[max(0, i - 1) : i + 2] = True
    free = ~fixed
    if not free.any():
        return path.copy(), 0

    base_step = np.diff(path, axis=0)
    attraction = path.copy()
    current = path.copy()
    iterations = 0
    for _ in range(4):
        step = np.linalg.norm(np.diff(current, axis=0), axis=1)
        adapt = np.clip(0.018 / np.maximum(step, 0.008), 0.35, 2.0)
        matrix = ident + effort * (
            0.58 * jerk.T @ jerk + 0.12 * (velocity.T * adapt) @ velocity
        )
        rhs = attraction.copy()
        if exit_toward is not None:
            travel = exit_toward - path[-1]
            distance = np.linalg.norm(travel)
            tail = base_step[-1]
            if (
                distance > 0.03
                and tail @ travel >= -0.20 * np.linalg.norm(tail) * distance
            ):
                row = velocity[-1]
                target = 0.62 * tail + 0.38 * travel / distance * np.linalg.norm(tail)
                matrix += 0.50 * effort * np.outer(row, row)
                rhs += 0.50 * effort * np.outer(row, target)
        proposal = current.copy()
        proposal[free] = solve(
            matrix[np.ix_(free, free)],
            rhs[free] - matrix[np.ix_(free, fixed)] @ path[fixed],
            assume_a="pos",
        )
        difference = proposal - path
        scale = np.maximum(1.0, np.linalg.norm(difference, axis=1) / 0.030)
        proposal = path + difference / scale[:, None]
        old_length, new_length = length(path), length(proposal)
        # Keep directed progress through the stroke and avoid collapsing its shape.
        progress = (np.diff(proposal, axis=0) * base_step).sum(1)
        if not 0.92 * old_length <= new_length <= 1.025 * old_length or np.any(
            progress < -0.00012
        ):
            break
        if local_jerk([proposal]) > 1.005 * local_jerk([current]) + 1e-8:
            break
        change = np.linalg.norm(proposal - current, axis=1).max()
        current = proposal
        iterations += 1
        if change < 0.00015:
            break
    return current, iterations


def refine(paths, effort=1.0):
    if not effort:
        return tuple(paths), {"iterations": 0, "trims": 0}
    sampled = sample_glyph(paths)
    trimmed = []
    trims = 0
    for i, p in enumerate(sampled):
        proposal, edited = trim_trace(p)
        if edited and not contact_anchors(sampled, i)[-1]:
            trimmed.append(resample(proposal, SAMPLES))
            trims += 1
        else:
            trimmed.append(p)
    updated, steps = [], 0
    for i, p in enumerate(trimmed):
        anchor = contact_anchors(trimmed, i)
        following = trimmed[i + 1][0] if i + 1 < len(trimmed) else None
        q, count = trajectory(p, anchor, effort=effort, exit_toward=following)
        before, after = exit_cost(p, following), exit_cost(q, following)
        if before is not None and after is not None and after > before + 0.02:
            # Keep the actual terminal gesture when the positional objective pulls it away.
            anchor[-5:] = True
            q, count = trajectory(p, anchor, effort=effort)
            retained = exit_cost(q, following)
            if retained is not None and retained > before + 0.02:
                q, count = p, 0
        steps += count
        updated.append(q)
    return tuple(updated), {"iterations": steps, "trims": trims}
