"""Conservative, acceleration-limited replay of linear XYZ blocks."""

import itertools
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Block:
    end: tuple
    feed: float
    mode: str
    stroke: int
    target_pressure: float = 0.0
    dwell: float = 0.0


def axis_limit(unit, limits):
    result = np.divide(
        limits, np.abs(unit), out=np.full_like(unit, np.inf), where=np.abs(unit) > 1e-12
    )
    return result.min(axis=-1)


def replay(blocks, cfg):
    if not blocks:
        return []
    xy = np.array([cfg.start_xyz_mm, *(b.end for b in blocks)], float)
    delta = np.diff(xy, axis=0)
    length = np.linalg.norm(delta, axis=1)
    unit = delta / np.maximum(length[:, None], 1e-12)
    accel = axis_limit(unit, np.asarray(cfg.accel_mm_s2))
    feed = np.array([b.feed for b in blocks], float)
    caps = np.zeros(len(length) + 1)
    for i, (first, second) in enumerate(itertools.pairwise(blocks), 1):
        if first.mode != second.mode or min(length[i - 1 : i + 1]) < 1e-9:
            continue
        dot = float(np.clip(unit[i - 1] @ unit[i], -1, 1))
        factor = math.sqrt((dot + 1) / 2)
        turn_delta = unit[i] - unit[i - 1]
        turn_direction = turn_delta / max(float(np.linalg.norm(turn_delta)), 1e-12)
        corner_accel = axis_limit(turn_direction, np.asarray(cfg.accel_mm_s2))
        accel_budget = (
            min(float(accel[i - 1]), float(accel[i]), float(corner_accel)) * 0.5
        )
        junction = math.sqrt(
            accel_budget * cfg.corner_mm * factor / max(1 - factor, 1e-12)
        )
        caps[i] = min(feed[i - 1], feed[i], junction)
    # The forward/backward envelope uses a local axis-projected acceleration budget.
    for i, distance in enumerate(length):
        a = 0.5 * accel[i] if distance > 1e-9 else 0.0
        caps[i + 1] = min(caps[i + 1], math.sqrt(caps[i] ** 2 + 2 * a * distance))
    for i in reversed(range(len(length))):
        distance = length[i]
        a = 0.5 * accel[i] if distance > 1e-9 else 0.0
        caps[i] = min(caps[i], math.sqrt(caps[i + 1] ** 2 + 2 * a * distance))
    rows, clock = [], 0.0
    for i, block in enumerate(blocks):
        distance = float(length[i])
        if block.dwell:
            clock_end = clock + block.dwell
            values = (0, 0, 0, 0, 0)
        else:
            a = 0.5 * float(accel[i])
            v0, v1 = caps[i : i + 2]
            peak = min(feed[i], math.sqrt(a * distance + 0.5 * (v0 * v0 + v1 * v1)))
            moving = (2 * peak - v0 - v1) / a
            used = (2 * peak * peak - v0 * v0 - v1 * v1) / (2 * a)
            coast = max(0, distance - used) / peak
            clock_end = clock + moving + coast
            accel_s, decel_s = (peak - v0) / a, (peak - v1) / a
            values = (v0, peak, v1, accel_s, decel_s)
        rows.append(
            {
                "from": xy[i].tolist(),
                "to": xy[i + 1].tolist(),
                "start_s": round(clock, 7),
                "end_s": round(clock_end, 7),
                "mode": block.mode,
                "stroke": block.stroke,
                "feed_mm_s": block.feed,
                "pressure_target": block.target_pressure,
                "entry_mm_s": round(float(values[0]), 6),
                "peak_mm_s": round(float(values[1]), 6),
                "exit_mm_s": round(float(values[2]), 6),
                "accel_s": round(float(values[3]), 7),
                "decel_s": round(float(values[4]), 7),
                "accel_axis_mm_s2": (np.abs(unit[i]) * 0.5 * accel[i]).round(5).tolist()
                if not block.dwell
                else [0, 0, 0],
            }
        )
        clock = clock_end
    return rows
