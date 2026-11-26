"""Ordered, role-specific writing plans and guarded detail shortening."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial.distance import cdist

from ..designed_hand.kana import KANA, SMALL, VOICED
from ..designed_hand.model import Glyph, Part, bounds, parse, transform
from ..designed_hand.model import Hand as BaseHand
from ..geometry import arc_samples

STYLES = ("neat", "fluent", "quick")

# Authored on the same 100-unit cell as Phase 3.11. The compact left 木
# has a short right stroke and its upright ends in a small upward hook.
WOOD = {
    "solo": "M14 38 Q43 41 85 32 | M51 11 C50 37 45 62 49 89 | M48 40 C40 56 27 66 12 73 | M52 43 C59 57 72 68 90 71",
    "left": "M14 36 Q44 38 89 31 | M54 12 C50 40 49 72 51 86 Q52 91 58 85 | M48 38 C42 52 28 65 12 71 | M56 49 Q69 53 81 61",
    "right": "M13 39 Q51 38 87 30 | M49 12 Q45 54 47 90 | M45 40 Q36 60 15 71 | M51 42 C62 56 74 70 92 76",
    "top": "M14 34 Q46 34 83 29 | M52 13 Q47 48 47 78 | M47 38 Q34 58 13 66 | M53 36 Q71 57 88 61",
    "nested": "M13 38 Q51 36 87 30 | M54 13 Q50 45 48 82 Q51 85 58 80 | M47 40 Q37 59 13 68 | M56 48 Q72 51 83 58",
}

WATER = {
    "neat": "M32 17 Q49 21 57 29 | M19 42 Q32 44 46 53 | M18 79 C36 70 56 55 81 46",
    "fluent": "M34 17 Q47 19 56 29 | M17 42 Q30 41 45 51 | M18 79 C33 73 57 60 81 47",
    "quick": "M34 17 Q45 18 54 27 | M18 42 Q32 42 45 52 C48 56 28 70 19 78 C34 73 57 60 81 47",
}
# Shorter inner bars retain the outer frame and the identifying dots.
PART_PLANS = {
    (
        "目",
        "right",
    ): "M23 16 Q22 47 22 86 | M24 17 Q48 15 77 13 Q80 42 76 84 | M29 40 Q50 37 69 36 | M29 57 Q49 56 70 53 | M23 79 Q50 76 76 76",
    (
        "日",
        "top",
    ): "M22 22 Q23 48 22 80 | M24 23 Q51 18 79 18 Q80 45 76 80 | M29 49 Q53 47 72 46 | M23 77 Q53 74 76 74",
    (
        "言",
        "left",
    ): "M43 14 Q52 16 58 22 | M15 31 Q53 30 86 25 | M28 44 Q51 43 70 41 Q48 48 32 55 Q50 54 68 51 | M28 65 Q27 74 29 86 | M30 66 Q54 61 74 63 L72 82 Q52 81 30 83",
    (
        "心",
        "bottom",
    ): "M21 48 Q16 57 11 65 | M31 45 C28 66 42 79 65 78 Q75 76 80 62 | M44 31 Q53 34 60 42 | M70 38 Q82 44 89 55",
    (
        "糸",
        "left",
    ): "M51 14 Q38 29 28 33 L44 37 | M67 21 Q53 35 28 51 L65 47 | M58 38 Q66 44 70 53 | M50 52 L48 82 Q46 84 40 78 | M32 66 Q28 72 22 75 | M64 65 Q72 68 76 73",
    (
        "⻌",
        "nyo",
    ): "M25 15 Q32 21 39 28 | M15 46 Q26 42 34 40 L29 54 Q38 60 31 67 Q27 73 18 76 C40 75 66 92 93 79",
}

# Authored motions keep their order. Marks are built separately by the base hand.
FLUENT_KANA = {
    "い": "M23 27 C17 44 21 69 31 70 Q37 68 42 57 | M59 24 Q73 31 78 55",
    "し": "M36 18 C31 39 27 66 43 77 C54 87 72 74 81 60",
    "つ": "M17 42 C38 30 68 23 79 39 C87 56 59 74 39 76",
    "へ": "M13 55 C25 50 40 30 46 30 C51 31 68 51 89 59",
    "く": "M60 15 C52 30 36 42 29 48 C22 54 44 64 65 84",
    "も": "M45 15 C40 35 32 60 42 74 C53 86 75 79 77 61 | M22 33 Q43 34 65 28 | M19 51 Q44 51 61 46",
    "お": "M16 34 Q38 34 60 25 | M40 15 C39 38 37 68 42 75 C42 83 21 77 19 68 C18 57 49 44 68 46 C89 48 82 75 65 78 | M68 21 Q78 25 83 33",
    "か": "M14 36 C33 33 61 23 59 38 Q53 68 43 78 L36 72 | M41 15 C37 34 27 58 17 73 | M67 28 Q78 38 83 55",
}
QUICK_KANA = {
    "に": "M27 22 C21 43 17 66 24 73 L33 62 | M43 39 Q58 33 76 34 | M46 57 C35 69 54 76 81 68",
    "こ": "M25 33 C42 26 64 26 73 30 Q73 34 67 37 | M28 52 C15 65 32 75 57 73 L79 67",
    "た": "M15 34 Q37 31 60 24 | M39 16 Q32 47 16 75 | M49 46 Q63 39 77 43 Q62 48 50 59 C41 72 60 78 83 73",
    "せ": "M11 39 Q48 32 89 30 | M64 17 C66 34 64 57 57 55 Q43 48 31 51 C27 66 34 79 77 75",
    "は": "M22 25 C16 44 17 68 23 72 L33 59 | M41 38 Q61 37 83 28 | M63 15 C62 34 75 77 56 81 C39 86 36 69 53 64 Q69 61 87 77 L90 73",
    "の": "M52 27 C52 44 32 79 22 72 C6 64 19 41 39 31 C60 20 84 29 85 49 Q87 70 60 81",
    "る": "M24 27 Q46 25 69 20 Q59 38 25 60 C47 46 79 42 80 60 C81 75 53 85 41 80 C33 74 48 68 57 79",
}


@dataclass(frozen=True)
class Settings:
    max_detail_trim: float = 0.16
    minimum_detail_length: float = 11.0
    outer_guard: float = 5.0
    contact_guard: float = 4.4


@dataclass(frozen=True)
class Weight:
    score: float
    protected: bool
    length: float


def weights(glyph, config):
    """Score visible support and protect contact points, extremes and short marks."""
    paths = [arc_samples(c, 41) for c in glyph.curves]
    cloud = np.concatenate(paths)
    low, high = cloud.min(0), cloud.max(0)
    lengths = [float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in paths]
    labels = [
        (p.name, p.role, p.authored, len(p.curves))
        for p in glyph.parts
        for _ in p.curves
    ]
    result = []
    for i, (points, length, (name, role, authored, count)) in enumerate(
        zip(paths, lengths, labels, strict=True)
    ):
        tips = points[[0, -1]]
        outer = float(np.min(np.minimum(tips - low, high - tips))) < config.outer_guard
        references = [p for j, p in enumerate(paths) if i != j]
        contact = (
            bool(references)
            and float(cdist(tips, np.concatenate(references)).min())
            < config.contact_guard
        )
        small = length < config.minimum_detail_length or role == "mark" or name == "丶"
        hard = small or outer or contact or count == 1 or not authored
        support = min(1.0, length / max(1.0, np.quantile(lengths, 0.82)))
        score = 0.50 * support + 0.25 * outer + 0.20 * contact + 0.25 * small
        result.append(Weight(float(min(1.0, score)), hard, length))
    return result


def shorten(cubic, t):
    """Restrict a cubic to [0, t], retaining its start and tangent."""
    a, b, c, d = cubic
    ab, bc, cd = a + t * (b - a), b + t * (c - b), c + t * (d - c)
    p = ab + t * (bc - ab)
    q = bc + t * (cd - bc)
    return np.array([a, ab, p, p + t * (q - p)])


def wood_role(char, part, box):
    if char == "木":
        return "solo"
    if char == "想" and part.role == "left":
        return "nested"
    if char == "森" and not part.role:
        return "left" if float((box[0] + box[2]) / 2) < 45 else "right"
    return part.role


def planned_part(char, part, style):
    if not part.authored:
        return part, ""
    box = bounds(part.curves)
    name, role = part.name, part.role
    spec, reason = None, ""
    if name == "木" and style != "neat":
        local = wood_role(char, part, box)
        spec = WOOD.get(local)
        if spec:
            # Leave room between the two boxes even when they overlap slightly.
            if char != "木" and local in {"left", "nested"}:
                box[2] -= min(4.5, (box[2] - box[0]) * 0.12)
            reason = "wood-" + local
    if name == "氵" and role == "left" and (style != "neat" or char in "河注"):
        spec = WATER["neat" if char == "河" else style]
        if char == "河":
            box = np.array([10.0, 18.0, 36.0, 77.0])
        reason = "water-three" if style != "quick" or char == "河" else "water-joined"
    if char == "河" and name == "可":
        box = np.array([40.0, 15.5, 94.0, 84.5])
        spec = "M12 26 Q49 24 87 19 | M27 43 Q27 54 27 71 | M28 44 Q43 41 56 40 L54 65 | M28 66 Q42 65 55 62 | M72 23 L69 78 Q69 89 55 82"
        reason = "river-right"
    if char == "注" and name == "丶" and role == "top":
        spec, box, reason = (
            "M0 0 Q4 2 10 8",
            np.array([58.0, 12.0, 68.0, 20.0]),
            "top-dot",
        )
    if char == "早" and name == "日" and role == "top":
        spec, box, reason = (
            PART_PLANS["日", "top"],
            np.array([27.0, 13.0, 74.0, 48.5]),
            "early-upper",
        )
    if char == "早" and name == "十" and role == "bottom":
        spec = "M12 43 Q45 39 88 36 | M51 13 Q49 45 48 87"
        box, reason = np.array([13.0, 50.0, 89.0, 89.0]), "early-lower"
    if spec is None and style != "neat":
        spec = PART_PLANS.get((name, role))
        reason = f"{name}-{role}" if spec else ""
    if spec is None:
        return part, ""
    return Part(name, role, transform(parse(spec), box), True), reason


class Hand:
    def __init__(self, reference, style, config):
        if style not in STYLES:
            raise ValueError(f"Unknown style {style!r}")
        self.base = BaseHand(reference)
        self.style = style
        self.config = config
        self.plan = lru_cache(maxsize=1536)(self.make)

    def glyph(self, char, mode="learned", joined=True):
        return self.plan(char, mode, joined)[0]

    def make(self, char, mode, joined):
        baseline = self.base.glyph(char, mode, joined)
        if mode == "reference":
            return baseline, (), 0
        plain = VOICED.get(char, SMALL.get(char, char))
        spec = QUICK_KANA.get(plain) if self.style == "quick" else None
        if spec is None and self.style != "neat":
            spec = FLUENT_KANA.get(plain)
        # Keep baseline transforms of small kana and voiced marks intact.
        if spec and char in KANA and plain == char:
            return (
                Glyph(
                    (Part(char, "", parse(spec), True),),
                    baseline.source,
                    baseline.variant,
                ),
                ("kana-motion",),
                0,
            )
        adjusted = [planned_part(char, part, self.style) for part in baseline.parts]
        staged = Glyph(
            tuple(part for part, _ in adjusted), baseline.source, baseline.variant
        )
        reasons = tuple(reason for _, reason in adjusted if reason)
        if self.style == "neat" or plain in KANA:
            return staged, reasons, 0
        profile = iter(weights(staged, self.config))
        trimmed, total = [], 0
        for part in staged.parts:
            curves = []
            for path in part.curves:
                weight = next(profile)
                length_cut = self.config.max_detail_trim * (
                    1.0 if self.style == "fluent" else 1.55
                )
                if (
                    not weight.protected
                    and weight.score <= 0.48
                    and len(path) == 1
                    and 15 < weight.length <= 34
                ):
                    candidate = shorten(path[0], 1 - length_cut)[None]
                    if np.linalg.norm(candidate[-1, -1] - path[-1, -1]) <= 4.5:
                        path = candidate
                        total += 1
                curves.append(path)
            trimmed.append(Part(part.name, part.role, tuple(curves), part.authored))
        return Glyph(tuple(trimmed), staged.source, staged.variant), reasons, total
