"""Plan speed-dependent corner transitions and terminal goals."""

import unicodedata

import numpy as np
from scipy.spatial.distance import cdist

from ..geometry import arc_samples
from ..phase14.geometry import unit
from ..phase70.hand import guards, paths
from ..phase80.plan import C, H, L, R, cubic, split


def cadence(slot, phrase):
    count = len(slot["strokes"])
    is_kana = any(
        kind in unicodedata.name(slot["character"], "")
        for kind in ("HIRAGANA", "KATAKANA")
    )
    return float(
        np.clip(
            (1.10 if is_kana else 1.0)
            - 0.019 * max(0, count - 3)
            - (0.09 if phrase else 0),
            0.72,
            1.12,
        )
    )


def rounded_corner(left, right, speed):
    """Replace a sharp join by a C1 fillet of bounded travel."""
    pivot = left[-1]
    into, away = left[-1] - left[-2], right[1] - right[0]
    a, b = np.linalg.norm(left[-1] - left[0]), np.linalg.norm(right[-1] - right[0])
    if min(np.linalg.norm(into), np.linalg.norm(away), a, b) < 1.3:
        return None
    angle = np.degrees(np.arccos(np.clip(unit(into) @ unit(away), -1, 1)))
    if not 35 < angle < 146:
        return None
    # Turning distance grows with the square of requested entry speed. In this
    # 100-unit cell the spatial guard limits how much of the corner can be cut.
    trim = min(4.8, 0.18 * min(a, b), 0.64 + 3.2 * (speed / 81) ** 2)
    q = min(0.33, trim / (3 * np.linalg.norm(into)))
    r = min(0.33, trim / (3 * np.linalg.norm(away)))
    first = split(left, 1 - q)[0]
    second = split(right, r)[-1]
    x, y = first[-1], second[0]
    toward, outgoing = unit(x - first[-2]), unit(second[1] - y)
    fillet = cubic(
        x,
        y,
        toward * 1.54 * np.linalg.norm(pivot - x),
        outgoing * 1.54 * np.linalg.norm(y - pivot),
    )
    return first, fillet, second


def rounded_stroke(curve, speed):
    built = [curve[0]]
    changed = 0
    for right in curve[1:]:
        corner = rounded_corner(built[-1], right, speed)
        if corner is None:
            built.append(right)
        else:
            built[-1:] = corner
            changed += 1
    return np.asarray(built), changed


def terminal(curve, goal, velocity, following, anticipate):
    last = curve[-1]
    end = last[-1]
    axis = unit(end - last[-2])
    length = np.linalg.norm(last[-1] - last[0])
    if length < 1.5 or np.linalg.norm(axis) < 0.1:
        return curve
    # The intended terminal direction is a task goal, constrained by the exit
    # tangent, the next downstroke, and the time available before release.
    strength = (velocity - 57.0) / 53.0
    reach = {L: 1.55, R: 2.6, H: 1.35, C: 0.82}[goal] * strength
    reach = np.clip(reach * min(length / 3, 1), -0.18 * length, 3.0)
    normal = np.array([-axis[1], axis[0]])
    turn = 0.20 * strength * (-1 if goal in {L, H} else 1)
    if anticipate and following is not None:
        toward = following[0, 0] - end
        if 5 < np.linalg.norm(toward) < 78:
            turn += np.clip(
                normal @ unit(toward) * (0.04 + 0.065 * max(0, strength)), -0.1, 0.1
            )
    destination = end + reach * (axis + turn * normal)
    vec = unit(axis + turn * normal)
    built = curve.copy()
    built[-1, -1] = destination
    built[-1, -2] = destination - vec * np.linalg.norm(end - last[-2])
    return built


def plan_slot(slot, settings, phrase=False, *, anticipate=True):
    strokes = slot["strokes"]
    pace = cadence(slot, phrase)
    slot = {**slot, "pace_factor": pace, "phrase_start": phrase}
    if (
        not strokes
        or settings["shape_mode"] == "fixed"
        or slot["source"] == "edited"
        or slot["alt"] != "hand"
    ):
        return slot
    base = tuple(np.asarray(row["cubics"]) for row in strokes)
    samples = list(paths(base))
    revised = []
    speed = settings["draw_speed"] * pace
    for i, (row, curve) in enumerate(zip(strokes, base, strict=True)):
        intent = row["movement"]
        goal = intent["goal"]
        candidate, corners = rounded_stroke(curve, speed)
        following = base[i + 1] if i + 1 < len(base) else None
        if goal in {L, R, H, C} and intent["intent"] != "inferred":
            candidate = terminal(candidate, goal, speed, following, anticipate)
        if not corners and np.array_equal(candidate, curve):
            revised.append(row)
            continue
        moved = arc_samples(candidate, 27)
        delta = cdist(samples[i], moved)
        reason = guards((curve,), (candidate,), samples[:i] + samples[i + 1 :])
        if reason or max(delta.min(0).max(), delta.min(1).max()) > 3.0:
            revised.append(
                {**row, "movement": {**intent, "dynamic_rejected": reason or "reach"}}
            )
            continue
        samples[i] = moved
        revised.append(
            {
                **row,
                "cubics": candidate.round(5).tolist(),
                "movement": {**intent, "dynamic": True, "rounded_corners": corners},
            }
        )
    return {**slot, "strokes": revised}
