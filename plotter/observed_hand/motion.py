"""Learn a bank of directed pen movements and reconstruct strokes in a chord frame."""

from dataclasses import dataclass

import numpy as np

from .corpus import MEASURED, normalize, resample

POINTS = 17


@dataclass(slots=True)
class Motion:
    path: np.ndarray
    direction: np.ndarray
    length: float
    area: np.ndarray


def describe(points):
    line = resample(points, POINTS)
    delta = line[-1] - line[0]
    length = float(np.linalg.norm(delta))
    traveled = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    # Closed strokes and long detours have no stable chord coordinate system.
    if length < 0.055 or length < 0.40 * traveled:
        return None
    direction = delta / length
    normal = np.array([-direction[1], direction[0]])
    frame = (line - line[0]) @ np.stack((direction, normal), axis=1) / length
    return Motion(
        frame,
        direction,
        length,
        np.mean(
            np.abs(
                frame - np.column_stack((np.linspace(0, 1, POINTS), np.zeros(POINTS)))
            ),
            axis=0,
        ),
    )


class Movements:
    def __init__(self, records):
        bank = [
            (s, motion)
            for s in records
            if s.split == "train" and s.source in MEASURED
            for path in normalize(s.paths)
            if (motion := describe(path)) is not None
        ]
        self.records = [s for s, _ in bank]
        self.paths = np.array([m.path for _, m in bank]).reshape((-1, POINTS, 2))
        self.directions = np.array([m.direction for _, m in bank]).reshape((-1, 2))
        self.lengths = np.array([m.length for _, m in bank])
        self.areas = np.array([m.area for _, m in bank]).reshape((-1, 2))
        self.chars = np.array([s.character for s in self.records])
        self.writers = np.array([s.writer or "" for s in self.records])

    def restore(self, points, character, writer, rng, *, conservative=False):
        q = describe(points)
        if q is None or not len(self.paths):
            return points, None
        shape = np.sqrt(((self.paths - q.path) ** 2).mean(axis=(1, 2)))
        angle = 1 - self.directions @ q.direction
        length = np.abs(np.log(self.lengths / q.length))
        area = np.abs(self.areas - q.area).sum(axis=1)
        score = shape + 0.15 * angle + 0.075 * length + 0.30 * area
        # Try analogous strokes from other characters, ordered and without reversal.
        mask = (
            (self.chars != character) & (angle < 0.55) & (shape < 0.16) & (length < 1.2)
        )
        if conservative:
            mask &= (shape < 0.085) & (angle < 0.30)
        preferred = mask & (self.writers == writer)
        # Kana are usually absent for a known writer; prefer the anonymous kana corpus there.
        if "\u3040" <= character <= "\u30ff":
            kana = mask & (self.writers == "")
            if kana.any():
                preferred = kana
        candidates = np.flatnonzero(preferred if preferred.any() else mask)
        if not len(candidates):
            return points, None
        nearest = candidates[np.argsort(score[candidates], kind="stable")[:4]]
        best = nearest[score[nearest] <= score[nearest[0]] + 0.04]
        i = int(rng.choice(best))
        direction = q.direction
        normal = np.array([-direction[1], direction[0]])
        path = points[0] + q.length * (self.paths[i] @ np.stack((direction, normal)))
        return path, self.records[i].sample_id
