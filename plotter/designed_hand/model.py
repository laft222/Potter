"""Learn how an authored glyph allocates space to its ordered components."""

import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..data import stroke_cubics
from ..geometry import arc_samples
from .kana import CONNECTED, KANA, PUNCTUATION, SMALL, VOICED
from .kanji import COMPOSED, CORE, PARTS, RUNNING, SHAPES

ROLE = ("left", "right", "top", "bottom", "nyo", "nyoc", "kamae", "kamaec")
MODE = ("reference", "rules", "learned")


@dataclass(frozen=True)
class Part:
    name: str
    role: str
    curves: tuple
    authored: bool


@dataclass(frozen=True)
class Glyph:
    parts: tuple
    source: str
    variant: str = "separate"

    @property
    def curves(self):
        return tuple(c for part in self.parts for c in part.curves)


@lru_cache(maxsize=256)
def parse(spec):
    return tuple(stroke_cubics(p.strip()) for p in spec.split("|"))


def bounds(curves):
    points = np.concatenate([arc_samples(p, 31) for p in curves])
    return np.r_[points.min(0), points.max(0)]


def transform(curves, box):
    src = bounds(curves)
    ratio = (box[2:] - box[:2]) / np.maximum(src[2:] - src[:2], 0.3)
    return tuple((p - src[:2]) * ratio + box[:2] for p in curves)


def style_part(name, role, box, joined):
    variant = (
        RUNNING[name]
        if joined and name in RUNNING and role in {"left", "nyo"}
        else PARTS[name]
    )
    curves = transform(parse(variant), np.asarray(box, dtype=float))
    return Part(name, role, curves, True)


def made_kanji(character, joined):
    if character in COMPOSED:
        parts = tuple(
            style_part(n, r, box, joined) for n, r, *box in COMPOSED[character]
        )
    else:
        parts = (Part(character, "", parse(SHAPES[character]), True),)
    return Glyph(parts, "authored", "running" if joined else "separate")


def kana(character, joined):
    parent = VOICED.get(character, SMALL.get(character, character))
    if parent in PUNCTUATION:
        return Glyph(
            (Part(parent, "", parse(PUNCTUATION[parent]), True),),
            "authored punctuation",
        )
    marked, small = character in VOICED, character in SMALL
    variant = "running" if joined and parent in CONNECTED else "separate"
    paths = parse(CONNECTED[parent] if variant == "running" else KANA[parent])
    if small:
        paths = tuple((p - [50, 70]) * [0.70, 0.71] + [50, 73] for p in paths)
    if marked:
        box = bounds(paths)
        # Leave the top-right region for the mark, keeping the lower loop intact.
        right = min(76.0, box[2])
        paths = transform(paths, np.array([*box[:2], right, box[3]]))
        x = right + 6.5
        y = float(np.clip(box[1] - 3, 10, 22))
        mark = (
            "M0 4 C-1 -2 4 -5 8 -2 C13 2 8 9 3 8 Q0 7 0 4"
            if unicodedata.normalize("NFD", character).endswith("\u309a")
            else "M0 0 Q3 1 6 7 | M8 -3 Q12 0 15 4"
        )
        return Glyph(
            (
                Part(parent, "", paths, True),
                Part(
                    unicodedata.normalize("NFD", character)[-1],
                    "mark",
                    tuple(p + [x, y] for p in parse(mark)),
                    True,
                ),
            ),
            "authored kana with mark",
            variant,
        )
    return Glyph(
        (Part(parent, "", paths, True),),
        "authored small kana" if small else "authored",
        variant,
    )


def structural_parts(glyph):
    """Use contiguous labelled subtrees so replacements preserve stroke ordering."""
    candidates = []
    for node in glyph.components:
        name = node["element"]
        if name not in PARTS or name == glyph.character:
            continue
        indexes = [
            i
            for i, stroke in enumerate(glyph.strokes)
            if node["component_id"] in stroke.component_path
        ]
        if indexes and indexes == list(range(indexes[0], indexes[-1] + 1)):
            role = node["metadata"].get("position", "")
            candidates.append((indexes[0], indexes[-1] + 1, name, role))
    selected = {}
    used = set()
    for lo, hi, name, role in sorted(candidates, key=lambda c: (c[0], c[0] - c[1])):
        if any(i in used for i in range(lo, hi)):
            continue
        selected[lo] = (hi, name, role)
        used.update(range(lo, hi))
    if not selected:
        return (
            Part(
                glyph.character,
                "",
                tuple(s.cubics * 100.0 / 109 for s in glyph.strokes),
                False,
            ),
        )
    result = []
    i = 0
    while i < len(glyph.strokes):
        end, name, role = selected.get(i, (i + 1, "", ""))
        paths = tuple(s.cubics * 100.0 / 109 for s in glyph.strokes[i:end])
        result.append(Part(name, role, paths, bool(name)))
        i = end
    return tuple(result)


def features(box, role):
    size = box[2:] - box[:2]
    middle = (box[:2] + box[2:]) / 2
    return np.r_[
        1.0,
        (middle - 50.0) / 30.0,
        (size - 48.0) / 36.0,
        [float(r == role) for r in ROLE],
    ]


class Layout:
    def __init__(self, examples):
        self.count = len(examples)
        self.offsets = defaultdict(list)
        x = np.array(
            [features(original, role) for _, role, original, _ in examples]
        ).reshape(-1, 5 + len(ROLE))
        y = np.array([target - box for _, _, box, target in examples]).reshape(-1, 4)
        regularization = np.diag([0.6] + [2.8] * 4 + [1.6] * len(ROLE))
        self.coefficients = np.linalg.solve(x.T @ x + regularization, x.T @ y)
        for name, role, original, target in examples:
            self.offsets[name, role].append(
                target - original - features(original, role) @ self.coefficients
            )

    def predict(self, name, role, box):
        if role not in ROLE:
            return box
        predicted = features(box, role) @ self.coefficients
        offsets = self.offsets.get((name, role), ())
        if offsets:
            predicted += np.sum(offsets, axis=0) / (len(offsets) + 2.0)
        proposed = np.clip(box + np.clip(predicted, -7.5, 7.5), 5, 95)
        minimum = np.minimum((box[2:] - box[:2]) * 0.87, 14.0)
        proposed[2:] = np.maximum(proposed[2:], proposed[:2] + minimum)
        return proposed


class Hand:
    def __init__(self, reference, excluded=()):
        self.reference = reference
        self.excluded = frozenset(excluded)
        self.train = tuple(c for c in COMPOSED if c not in self.excluded)
        self.components = lru_cache(maxsize=512)(self.structure)
        self.glyph = lru_cache(maxsize=2048)(self.make)
        examples = []
        for c in self.train:
            if not reference.has(c):
                continue
            actual = {(n, r): np.array(b, dtype=float) for n, r, *b in COMPOSED[c]}
            for part in self.components(c):
                key = (part.name, part.role)
                if key in actual and part.role in ROLE:
                    examples.append(
                        (part.name, part.role, bounds(part.curves), actual.pop(key))
                    )
        self.layout = Layout(examples)

    def structure(self, character):
        return structural_parts(self.reference.read(character))

    def make(self, character, mode="learned", joined=True):
        if mode not in MODE:
            raise ValueError("Unknown glyph method")
        if mode != "reference":
            if (
                character in KANA
                or character in VOICED
                or character in SMALL
                or character in PUNCTUATION
            ):
                return kana(character, joined)
            if character in CORE and character not in self.excluded:
                return made_kanji(character, joined)
        if not self.reference.has(character):
            if character in PUNCTUATION:
                return kana(character, False)
            raise ValueError(f"No supported stroke sequence for {character!r}")
        if mode == "reference":
            paths = tuple(
                s.cubics * 100.0 / 109 for s in self.reference.read(character).strokes
            )
            return Glyph((Part(character, "", paths, False),), "KanjiVG reference")
        parts = self.components(character)
        complete = all(p.authored for p in parts)
        if not any(p.authored for p in parts):
            return Glyph(parts, "KanjiVG fallback")
        # A partly regenerated character alone is offered as a traceable fallback.
        output = []
        for p in parts:
            if not p.authored:
                output.append(p)
                continue
            box = bounds(p.curves)
            if mode == "learned" and complete:
                box = self.layout.predict(p.name, p.role, box)
            output.append(style_part(p.name, p.role, box, joined))
        return Glyph(
            tuple(output),
            "learned components"
            if complete and mode == "learned"
            else "rule components"
            if complete
            else "partial with KanjiVG",
            "running" if joined else "separate",
        )
