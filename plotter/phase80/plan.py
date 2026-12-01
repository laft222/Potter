"""Compile stroke intent into ordered writing primitives in a glyph cell."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from ..geometry import arc_samples
from ..phase14.geometry import infer_gesture, unit
from ..phase70.hand import guards, paths

# Stroke roles are authored against the experimental Phase 7 forms. A different
# stroke count bypasses a plan instead of silently shifting the assignments.
S = "stop"
L = "left-sweep"
R = "right-sweep"
H = "hook"
D = "dot"
C = "curve"
SCRIPTS = {
    "一": (S,),
    "十": (S, S),
    "上": (S, S, S),
    "正": (S, S, S, S, S),
    "小": (H, L, D),
    "水": (H, L, L, R),
    "心": (D, H, D, D),
    "手": (L, S, S, H),
    "人": (L, R),
    "大": (S, L, R),
    "木": (S, S, L, R),
    "永": (D, H, L, L, R),
    "道": (D, L, S, L, S, S, S, S, S, D, R),
    "風": (L, H, L, S, S, S, S, R, D),
    "飛": (H, L, D, S, L, L, H, L, D),
    "必": (D, L, H, D, D),
    "あ": (S, S, C),
    "め": (C, C),
    "む": (S, C, D),
    "す": (S, C),
    "の": (C,),
    "書": (S, S, S, S, S, S, S, S, S, S),
    "愛": (L, D, D, L, D, S, D, H, D, D, L, L, R),
    "夢": (S, S, S, S, S, S, S, S, D, S, L, L, D),
}
REFERENCE = {
    "㇐": S,
    "㇐a": S,
    "㇐b": S,
    "㇑": S,
    "㇑a": S,
    "㇒": L,
    "㇓": L,
    "㇏": R,
    "㇏a": R,
    "㇀": R,
    "㇔": D,
    "㇔a": D,
    "㇚": H,
    "㇃": H,
    "㇁": H,
    "㇂": H,
    "㇆": H,
    "㇆a": H,
    "㇈a": H,
    "㇟": H,
}


@dataclass(frozen=True)
class Action:
    # Spatial target and force/timing parameters share the same movement goal.
    exit_fraction: float
    release: float
    reach: float
    bow: float


ACTIONS = {
    S: Action(0, 0.89, -0.020, 0.020),
    L: Action(0.39, 0.61, 0.072, -0.145),
    R: Action(0.53, 0.69, 0.089, 0.145),
    H: Action(0.26, 0.84, 0.095, -0.075),
    D: Action(0, 0.70, 0, 0.025),
    C: Action(0.18, 0.79, 0.026, -0.024),
}


def fallback_kind(curve, em):
    ending = infer_gesture(curve, em).ending
    if ending == "sweep":
        return L if curve[-1, -1, 0] < curve[-1, -2, 0] else R
    return ending


def commands(character, curves, tags):
    script = SCRIPTS.get(character)
    if script and len(script) == len(curves):
        return [(name, "authored-intent") for name in script]
    if len(tags) == len(curves):
        return [
            (REFERENCE[tag], "reference-stroke-role")
            if tag in REFERENCE
            else (fallback_kind(curve, 100), "inferred")
            for tag, curve in zip(tags, curves, strict=True)
        ]
    return [(fallback_kind(curve, 100), "inferred") for curve in curves]


def cubic(a, b, va, vb):
    return np.array([a, a + va / 3, b - vb / 3, b])


def full_primitive(start, end, kind, gain):
    """Two movement goals with a shared tangent in a local chord frame."""
    action = ACTIONS[kind]
    span = np.linalg.norm(end - start)
    axis = unit(end - start)
    normal = np.array([-axis[1], axis[0]])
    end = end + axis * min(3.1, span * abs(action.reach)) * np.sign(action.reach) * gain
    turn_at = {L: 0.46, R: 0.57}.get(kind, 0.52)
    middle = start + (end - start) * turn_at + normal * span * action.bow * 0.59 * gain
    entering = axis + normal * action.bow * 2.4
    leaving = axis - normal * action.bow * 2.7
    return np.array(
        [
            cubic(start, middle, entering * span * 0.45, axis * span * 0.52),
            cubic(middle, end, axis * span * 0.52, leaving * span * 0.48),
        ]
    )


def split(c, t):
    a = c[:-1] * (1 - t) + c[1:] * t
    b = a[:-1] * (1 - t) + a[1:] * t
    p = b[0] * (1 - t) + b[1] * t
    return np.array((c[0], a[0], b[0], p)), np.array((p, b[1], a[-1], c[-1]))


def finish_primitive(curve, kind, gain):
    """Compose a terminal target with the incoming tangent of a complex stroke."""
    action = ACTIONS[kind]
    head, tail = split(curve[-1], 0.38)
    start, old = tail[0], tail[-1]
    tail_span = float(np.linalg.norm(old - start))
    if tail_span < 0.65:
        return curve
    outgoing = unit(old - tail[-2])
    incoming = unit(tail[1] - start)
    normal = np.array([-outgoing[1], outgoing[0]])
    reach = (
        np.clip(action.reach * tail_span * (3.8 if kind == H else 2.45), -1.4, 3.5)
        * gain
    )
    end = old + reach * (outgoing + action.bow * normal)
    tangent = outgoing + normal * action.bow * gain * 0.6
    # Lengths from the incoming plan bound the turn and preserve its join.
    replacement = cubic(
        start,
        end,
        incoming * (3 * np.linalg.norm(tail[1] - start)),
        unit(tangent) * (3 * np.linalg.norm(old - tail[2]) + abs(reach) * 0.5),
    )
    return np.concatenate((curve[:-1], head[None], replacement[None]))


def proposal(curve, kind, source, gain):
    if kind == D or source == "inferred":
        return curve, "retained"
    samples = arc_samples(curve, 31)
    length = np.linalg.norm(np.diff(samples, axis=0), axis=1).sum()
    span = np.linalg.norm(samples[-1] - samples[0])
    if span > 10 and span > 0.90 * length and kind in {S, L, R}:
        return full_primitive(samples[0], samples[-1], kind, gain), "body-primitive"
    return finish_primitive(curve, kind, gain), "terminal-primitive"


def build(slot, tags, settings, *, geometry=True):
    rows = slot["strokes"]
    if not rows:
        return slot
    original = tuple(np.asarray(row["cubics"], dtype=float) for row in rows)
    planned = slot["source"] != "edited" and slot["alt"] == "hand"
    editable = geometry and planned
    classified = (
        commands(slot["character"], original, tags)
        if planned
        else [(fallback_kind(c, 100), "inferred") for c in original]
    )
    sampled = list(paths(original))
    output = []
    for i, (row, curve, (name, source)) in enumerate(
        zip(rows, original, classified, strict=True)
    ):
        gain = float(settings[{L: "sweep", R: "sweep", H: "hook"}.get(name, "stop")])
        new, method = (
            proposal(curve, name, source, gain) if editable else (curve, "retained")
        )
        reason = ""
        if new is not curve:
            after = arc_samples(new, 27)
            delta = cdist(sampled[i], after)
            reason = guards((curve,), (new,), sampled[:i] + sampled[i + 1 :])
            if reason or max(delta.min(0).max(), delta.min(1).max()) > 5.4:
                new, method = curve, "retained"
                reason = reason or "shape-limit"
            else:
                sampled[i] = after
        output.append(
            {
                **row,
                "cubics": row["cubics"] if new is curve else new.round(5).tolist(),
                "movement": {
                    "goal": name,
                    "intent": source,
                    "geometry": method,
                    "reason": reason,
                },
            }
        )
    return {**slot, "strokes": output}
