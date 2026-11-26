"""Lay out authored strokes and choose variants from adjacent pen movements."""

import unicodedata
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.spatial.distance import cdist

from ..geometry import arc_samples
from ..natural_hand.generate import ALIASES
from ..phase25.layout import optical_distance
from .kana import CONNECTED, KANA, PUNCTUATION, SMALL, VOICED
from .model import Glyph, Part

FULL_WIDTH = 3.75
KANA_STYLE = set(KANA) | set(VOICED) | set(SMALL)
LIGATURE_EXIT = set("こすとにねのはまほよろんな")
LIGATURE_ENTRY = set("こつとひへん")


@dataclass(frozen=True)
class Placed:
    character: str
    glyph: Glyph
    cloud: np.ndarray
    axis: int

    @property
    def strokes(self):
        return self.glyph.curves


def cell(character, glyph, axis):
    small = character in SMALL
    if character in KANA_STYLE:
        scale = 0.89 if small else 0.92
        center = [51, 80]
    elif character in PUNCTUATION:
        scale, center = 0.74, [51, 65]
    else:
        scale, center = 1.02, [51, 79]
    parts = tuple(
        Part(
            p.name,
            p.role,
            tuple((s - center) * scale + center for s in p.curves),
            p.authored,
        )
        for p in glyph.parts
    )
    final = Glyph(parts, glyph.source, glyph.variant)
    cloud = np.concatenate([arc_samples(p, 25) for p in final.curves])
    return Placed(character, final, cloud, axis)


def direction(vec):
    return vec / max(np.linalg.norm(vec), 1e-9)


def unit_tangent(stroke, end):
    i, j = (-1, -3) if end else (2, 0)
    points = arc_samples(stroke, 35)
    return direction(points[i] - points[j])


def advance(left, right, spaces, context):
    axis = left.axis
    a, b = left.cloud, right.cloud
    min_step = a[:, axis].max() - b[:, axis].min()
    if left.character in PUNCTUATION:
        gap = 23.0
    elif right.character in PUNCTUATION:
        gap = 9.0
    elif left.character in KANA_STYLE and right.character in KANA_STYLE:
        gap = 10.5 if context else 15.5
    else:
        gap = 14.5
    if left.character == right.character:
        gap = max(gap, 15.0)
    optical, tight, strips = optical_distance(a, b, axis, strip=5.0)
    offset = max(min_step + 5.4, gap - optical)
    if strips:
        offset = max(offset, 7.0 - tight)
    return float(offset + 32 * spaces)


def transition(left, right, spaces):
    delta = np.eye(2)[left.axis] * advance(left, right, spaces, True)
    a, b = left.strokes[-1], right.strokes[0]
    travel = b[0, 0] + delta - a[-1, -1]
    turn = 2 - direction(travel) @ (unit_tangent(a, True) + unit_tangent(b, False))
    return min(np.linalg.norm(travel) / 85.0, 1.55) + 0.10 * turn


def choose(line, hand, mode, context, axis, policy):
    choices = []
    for pos, char in line:
        base = cell(char, hand.glyph(char, mode, policy == "running"), axis)
        options = [base]
        if (
            mode != "reference"
            and context
            and policy == "context"
            and (char in CONNECTED or VOICED.get(char) in CONNECTED)
        ):
            options.append(cell(char, hand.glyph(char, mode, True), axis))
        elif mode != "reference" and policy == "context":
            options = (
                [cell(char, hand.glyph(char, mode, True), axis)]
                if char not in KANA_STYLE
                else options
            )
        choices.append((pos, options))
    if not context or policy != "context":
        return [opts[0] for _, opts in choices]

    def penalties(index):
        position, candidates = choices[index]
        kana_neighbors = sum(
            line[j][1] in KANA_STYLE and abs(line[j][0] - position) == 1
            for j in (index - 1, index + 1)
            if 0 <= j < len(line)
        )
        return [
            0.0
            if i == 0
            else 0.04
            - 0.052 * kana_neighbors * (len(candidates[0].strokes) - len(item.strokes))
            for i, item in enumerate(candidates)
        ]

    scores = penalties(0)
    previous = []
    for index, ((i, old), (j, new)) in enumerate(pairwise(choices), 1):
        current, back = [], []
        for right, cost in zip(new, penalties(index), strict=True):
            outcomes = [
                s + transition(left, right, j - i - 1)
                for left, s in zip(old, scores, strict=True)
            ]
            best = int(np.argmin(outcomes))
            current.append(outcomes[best] + cost)
            back.append(best)
        scores = current
        previous.append(back)
    last = int(np.argmin(scores))
    selected = [choices[-1][1][last]]
    for (_, options), back in zip(
        reversed(choices[:-1]), reversed(previous), strict=True
    ):
        last = back[last]
        selected.append(options[last])
    return selected[::-1]


def bridge(left, right, delta):
    """Propose a fine pen-down continuation only for clear, short kana joins."""
    if left.character not in LIGATURE_EXIT or right.character not in LIGATURE_ENTRY:
        return None
    actual, following = left.strokes[-1], right.strokes[0]
    a, b = actual[-1, -1], following[0, 0] + delta
    vector = b - a
    gap = np.linalg.norm(vector)
    heading = direction(vector)
    if not 7 <= gap <= 29:
        return None
    t0, t1 = unit_tangent(actual, True), unit_tangent(following, False)
    if min(heading @ t0, heading @ t1) < 0.36:
        return None
    cubic = np.array([[a, a + t0 * gap / 3, b - t1 * gap / 3, b]])
    proposed = arc_samples(cubic, 19)
    other = np.concatenate([left.cloud, right.cloud + delta])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(proposed, axis=0), axis=1))]
    middle = proposed[(arc > 5.0) & (arc < arc[-1] - 5.0)]
    if len(middle) and cdist(middle, other).min() < 3.1:
        return None
    return cubic


def record(curves, offset, order, part, *, contact=False, uniform=False):
    if uniform:
        width = [FULL_WIDTH] * 4
    elif contact:
        width = [1.48, 1.14, 1.03, 1.39]
    else:
        length = float(
            np.linalg.norm(np.diff(arc_samples(curves, 26), axis=0), axis=1).sum()
        )
        # These are display widths, not estimates of pen pressure.
        thick = FULL_WIDTH if length >= 28 else 3.32
        width = [round(thick * v, 3) for v in (0.81, 1.06, 0.98, 0.61)]
    return {
        "order": order,
        "id": f"stroke-{order}",
        "cubics": (curves + offset).round(5).tolist(),
        "width": width,
        "component": part,
        "inter_glyph": contact,
    }


def document(
    hand,
    text,
    *,
    mode="learned",
    direction="horizontal",
    policy="context",
    links=False,
    uniform=False,
):
    if direction not in {"vertical", "horizontal"} or policy not in {
        "separate",
        "running",
        "context",
    }:
        raise ValueError("Invalid writing direction or variant policy")
    axis = int(direction == "vertical")
    glyphs, sequences = [], []
    for number, raw in enumerate(
        unicodedata.normalize("NFC", text).translate(ALIASES).splitlines()
    ):
        line = [(i, c) for i, c in enumerate(raw) if not c.isspace()]
        if not line:
            continue
        selected = choose(line, hand, mode, policy == "context", axis, policy)
        pos = -selected[0].cloud[:, axis].min() + line[0][0] * 32
        tied = False
        for i, current in enumerate(selected):
            offset = np.eye(2)[axis] * pos + np.eye(2)[1 - axis] * number * (
                119 if axis == 0 else -125
            )
            strokes = []
            for part in current.glyph.parts:
                for c in part.curves:
                    strokes.append(
                        record(c, offset, len(strokes) + 1, part.name, uniform=uniform)
                    )
            join = None
            if i < len(selected) - 1:
                follow = selected[i + 1]
                spaces = line[i + 1][0] - line[i][0] - 1
                step = advance(current, follow, spaces, policy == "context")
                if links and policy == "context" and not spaces and mode != "reference":
                    join = bridge(current, follow, np.eye(2)[axis] * step)
                    if join is not None:
                        strokes.append(
                            record(
                                join,
                                offset,
                                len(strokes) + 1,
                                "",
                                contact=True,
                                uniform=uniform,
                            )
                        )
                pos += step
            for j, s in enumerate(strokes):
                address = [len(glyphs), j]
                if (j == 0 and tied) or s["inter_glyph"]:
                    sequences[-1].append(address)
                else:
                    sequences.append([address])
            glyphs.append(
                {
                    "character": current.character,
                    "line": number + 1,
                    "source": current.glyph.source,
                    "variant": current.glyph.variant,
                    "components": [
                        {"name": p.name, "role": p.role, "authored": p.authored}
                        for p in current.glyph.parts
                    ],
                    "strokes": strokes,
                }
            )
            tied = join is not None
    if not glyphs:
        raise ValueError("Provide at least one visible character")
    return {
        "text": text,
        "style": "designed-pen",
        "direction": direction,
        "method": mode,
        "policy": policy,
        "variation": 0,
        "glyphs": glyphs,
        "pen_sequences": sequences,
        "coverage": dict(Counter(g["source"] for g in glyphs)),
    }
