"""Fit shared stroke shapes from the authored hand in an endpoint coordinate frame."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from ..designed_hand.kanji import CORE
from ..geometry import arc_samples

MOTIONS = {
    "㇐": "horizontal",
    "㇐a": "horizontal",
    "㇐b": "horizontal",
    "㇑": "upright",
    "㇑a": "upright",
    "㇒": "left-sweep",
    "㇓": "left-sweep",
    "㇏": "right-sweep",
    "㇀": "lift",
    "㇚": "hook",
}


@dataclass(frozen=True)
class Example:
    character: str
    curve: np.ndarray
    support: np.ndarray


def frame(curve):
    start, end = curve[0, 0], curve[-1, -1]
    dx, dy = end - start
    return start, np.array([[dx, dy], [-dy, dx]])


def coordinates(curve):
    start, matrix = frame(curve)
    scale = np.dot(matrix[0], matrix[0])
    return ((curve - start) @ matrix.T / scale) if scale > 25 else None


def fit(reference, baseline, excluded):
    examples = defaultdict(list)
    keys = []
    for char in sorted(set(CORE) - set(excluded)):
        if not reference.has(char):
            continue
        members = baseline.glyph(char, joined=False).curves
        canonical = reference.read(char).strokes
        if len(members) != len(canonical):
            continue
        for curve, stroke in zip(members, canonical, strict=True):
            name = MOTIONS.get(stroke.kind)
            original_direction = frame(stroke.cubics)[1][0]
            proposed_direction = frame(curve)[1][0]
            length = np.linalg.norm(original_direction) * np.linalg.norm(
                proposed_direction
            )
            if (
                not name
                or original_direction @ proposed_direction < 0.92 * length
                or not length
            ):
                continue
            local = coordinates(curve)
            if local is None:
                continue
            sample = arc_samples(local, 23)
            if np.max(np.abs(sample[:, 1])) > 0.45:
                continue
            examples[name].append(Example(char, local, sample))
            keys.append(char)
    medoids = {}
    for name, options in examples.items():
        if len(options) < 3:
            continue
        samples = np.array([x.support for x in options]).reshape(len(options), -1)
        distances = cdist(samples, samples)
        medoids[name] = options[int(np.argmin(np.median(distances, axis=1)))]
    return medoids, tuple(sorted(set(keys)))


def new_motion(original, example):
    """Create a new interior trajectory without moving the endpoints."""
    start, matrix = frame(original)
    if np.linalg.norm(matrix[0]) < 9:
        return None
    revised = example.curve @ matrix + start
    a, b = arc_samples(original, 28), arc_samples(revised, 28)
    distance = cdist(a, b)
    difference = max(distance.min(0).max(), distance.min(1).max())
    if not 0.8 < difference < 4.25:
        return None
    return revised
