"""Compose ordered paths from measured examples, learned movements, and credited fallbacks."""

import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

from ..geometry import arc_samples
from ..natural_hand.generate import ALIASES, PUNCT, SYMBOLS
from ..phase23.geometry import polyline
from ..phase25.common import category
from ..phase25.layout import optical_distance
from .corpus import MEASURED, WRITERS, normalize, resample
from .motion import Movements

METHODS = ("dictionary", "motion", "hybrid", "direct", "guarded", "mixed")
KANA_MARKS = {"\u3099": 2, "\u309a": 1}
OBSERVED = MEASURED | {"StrokeLOD + marks"}
EM = 80.0
WIDTH = 3.9


@dataclass(slots=True)
class Candidate:
    paths: tuple
    sample_id: str
    source: str
    writer: str | None
    cost: float


def smooth_curve(p):
    if len(p) > 8:
        length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        n = min(len(p), max(8, int(length / 2.6) + 1), 50)
        p = resample(p, n)
    return polyline(p, smooth=True)


def trace_signature(paths):
    points = np.concatenate(paths)
    angles = []
    for p in paths:
        if np.linalg.norm(p[-1] - p[0]) >= 0.06:
            angles.append(np.arctan2(*(p[-1] - p[0])[::-1]))
    hist, _ = np.histogram(angles, bins=8, range=(-np.pi, np.pi))
    span = np.ptp(points, axis=0)
    return np.r_[0.35 * span, hist / max(hist.sum(), 1)]


def ink_density(paths):
    clouds = []
    for p in paths:
        length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        clouds.append(resample(p, max(2, round(70 * length))))
    xy = np.concatenate(clouds)
    mass, _, _ = np.histogram2d(*xy.T, bins=18, range=[[-0.6, 0.6]] * 2)
    return gaussian_filter(mass, 1.0) / max(1.0, mass.sum())


def choose(candidates, rng, cross_axis):
    """Small beam with sample reuse penalties and consistent pen-up transitions."""
    beam = [(0.0, [], None, {})]
    for char, options in candidates:
        proposals = []
        preferred = {}
        for option in options:
            pen = option.paths[0][0], option.paths[-1][-1]
            preferred[option.sample_id] = (pen, float(rng.uniform(0.0, 0.065)))
        for cost, chosen, prior, last in beam:
            for option in options:
                pen, texture = preferred[option.sample_id]
                transition = (
                    0.0
                    if prior is None
                    else 0.28 * abs(pen[0][cross_axis] - prior[cross_axis])
                )
                reuse = (
                    0.26
                    if len(options) > 1 and last.get(char) == option.sample_id
                    else 0
                )
                proposals.append(
                    (
                        cost + option.cost + transition + texture + reuse,
                        [*chosen, option],
                        pen[1],
                        last | {char: option.sample_id},
                    )
                )
        beam = sorted(proposals, key=lambda item: item[0])[:5]
    return beam[0][1]


class Engine:
    methods = METHODS

    def __init__(self, records, reference, direct=None, fallback=None):
        self.reference = reference
        self.direct = direct
        self.fallback = fallback
        self.predict = lru_cache(maxsize=512)(direct.predict) if direct else None
        self.bank = Movements(records)
        self.lookup = defaultdict(list)
        self.shape = {}
        for s in records:
            if s.split not in ("train", "template"):
                continue
            paths = normalize(s.paths)
            self.lookup[s.character].append(s)
            self.shape[s.sample_id] = paths if s.source != "Tomoe" else None
        self.profile = {}
        # Estimate compatibility with the selected writer from shared kanji only.
        for writer in WRITERS.values():
            shapes = [
                self.shape[s.sample_id]
                for s in records
                if s.writer == writer and s.split == "train"
            ]
            self.profile[writer] = (
                np.median([trace_signature(p) for p in shapes], axis=0)
                if shapes
                else np.zeros(10)
            )

    def candidates(self, char, writer, method):
        rows = self.lookup[char]
        measured = [s for s in rows if s.source in MEASURED]
        own = [s for s in measured if s.writer == writer]
        group = (
            measured
            if method == "mixed"
            else own or [s for s in measured if s.writer is None]
        )
        base, *marks = unicodedata.normalize("NFD", char)
        if not group and marks and marks[-1] in KANA_MARKS:
            captured = self.accent_candidates(
                char, base, KANA_MARKS[marks[-1]], allow_structure=method == "guarded"
            )
            if captured:
                return captured
        if method == "guarded":
            return self.guarded_candidates(char, group)
        if not group:
            group = [s for s in rows if s.source == "Tomoe"][:1]
        if group:
            results = []
            for s in group:
                paths = (
                    self.shape[s.sample_id]
                    if s.source in MEASURED
                    else normalize(s.paths)
                )
                cost = 0.0
                if s.source in MEASURED and method != "mixed":
                    cost = 0.16 * float(
                        np.linalg.norm(trace_signature(paths) - self.profile[writer])
                    )
                results.append(Candidate(paths, s.sample_id, s.source, s.writer, cost))
            return results
        key = unicodedata.normalize("NFKC", char)
        if char in SYMBOLS:
            paths = [np.asarray(p, dtype=float) for p in SYMBOLS[char]]
            return [
                Candidate(normalize(paths), f"symbol-{ord(char):x}", "symbol", None, 0)
            ]
        if not self.reference.has(key):
            raise ValueError(f"No ordered stroke data for {char!r}")
        paths = [arc_samples(s.cubics, 24) for s in self.reference.read(key).strokes]
        return [
            Candidate(
                normalize(paths), f"U+{ord(char):04X}", "KanjiVG fallback", None, 0
            )
        ]

    def guarded_candidates(self, char, captures):
        paths, _, _, _ = self.fallback.base(char, "clear", True)
        signed = normalize([arc_samples(p, 33) for p in paths])
        anchor = ink_density(signed)
        candidates = []
        for sample in captures:
            actual = self.shape[sample.sample_id]
            diverge = float(np.abs(ink_density(actual) - anchor).sum())
            if diverge <= (0.82 if sample.writer or char == "の" else 0.64):
                candidates.append(
                    Candidate(
                        actual,
                        sample.sample_id,
                        sample.source,
                        sample.writer,
                        0.35 * diverge,
                    )
                )
        if candidates:
            return candidates
        return [
            Candidate(
                signed, f"fallback-{ord(char):x}", "Prior glyph fallback", None, 0
            )
        ]

    def accent_candidates(self, char, plain, mark_count, *, allow_structure=False):
        options = [s for s in self.lookup[plain] if s.source == "StrokeLOD"]
        template = next((s for s in self.lookup[char] if s.source == "Tomoe"), None)
        if not options:
            return []
        if template:
            anchor = template.paths
        elif allow_structure and self.reference.has(char):
            anchor = [
                arc_samples(s.cubics, 24) for s in self.reference.read(char).strokes
            ]
        else:
            return []
        if len(anchor) <= mark_count:
            return []
        reference = anchor[:-mark_count]
        points = np.concatenate(reference)
        low, high = points.min(0), points.max(0)
        scale = np.ptp(points, axis=0).max()
        if scale <= 0:
            return []
        center = (low + high) / 2
        marks = [(p - center) / scale for p in anchor[-mark_count:]]
        candidates = []
        for sample in options:
            body = self.shape[sample.sample_id]
            # Move the credited marks outside measured ink if the upper-right corner is occupied.
            knot = np.concatenate(body)
            mark = np.concatenate(marks)
            shift = np.zeros(2)
            for _ in range(8):
                if cdist(knot, mark + shift).min() >= 0.078:
                    break
                shift += [0.028, -0.021]
            joined = (*body, *(p + shift for p in marks))
            candidates.append(
                Candidate(joined, sample.sample_id, "StrokeLOD + marks", None, 0.05)
            )
        return candidates

    def glyph(self, char, sample, method, writer, rng):
        paths = sample.paths
        donors = [None] * len(paths)
        diagnostics = None
        transfer = method == "motion" or (
            method == "hybrid" and sample.source not in OBSERVED
        )
        if transfer and category(char) not in {"punct", "latin", "digit"}:
            generated = [
                self.bank.restore(p, char, writer, rng, conservative=method == "hybrid")
                for p in paths
            ]
            paths, donors = zip(*generated, strict=True)
        if method == "direct" and self.predict is not None:
            pred, diagnostics = self.predict(char, writer)
            if pred:
                return pred, "direct GRU", [None] * len(pred), diagnostics
        return paths, sample.source, donors, diagnostics

    def document(
        self,
        text,
        style="native",
        method="dictionary",
        direction="horizontal",
        seed=3737,
        *,
        compact=False,
    ):
        if (
            style not in WRITERS
            or method not in self.methods
            or direction not in ("horizontal", "vertical")
        ):
            raise ValueError("Unknown writer, method or writing direction")
        if method == "direct" and self.direct is None:
            raise ValueError("Fit a direct trajectory model first")
        if method == "guarded" and self.fallback is None:
            raise ValueError("The guarded approach requires a fallback glyph provider")
        writer = WRITERS[style]
        rng = np.random.default_rng(seed)
        axis = int(direction == "vertical")
        basis = np.eye(2)
        glyphs = []
        for row, line in enumerate(
            unicodedata.normalize("NFC", text).translate(ALIASES).splitlines()
        ):
            chars = [(i, c) for i, c in enumerate(line) if not c.isspace()]
            if not chars:
                continue
            pool = [(c, self.candidates(c, writer, method)) for _, c in chars]
            chosen = (
                [opts[int(rng.integers(len(opts)))] for _, opts in pool]
                if method == "mixed"
                else choose(pool, rng, 1 - axis)
            )
            previous = None
            last_column, last_char = -1, None
            for (column, c), sample in zip(chars, chosen, strict=True):
                paths, source, donors, diagnostic = self.glyph(
                    c, sample, method, writer, rng
                )
                paths = place_size(paths, c, axis)
                curves = [smooth_curve(p) for p in paths]
                cloud = np.concatenate([arc_samples(p, 24) for p in curves])
                spaces = 31 * (column - last_column - 1)
                if previous is None:
                    advance = float(spaces - cloud[:, axis].min())
                else:
                    desired = spacing(c, last_char, compact) + spaces
                    shift, tight, strips = optical_distance(
                        previous, cloud, axis, strip=5.0
                    )
                    advance = (
                        max(desired - shift, (WIDTH + 2.1) - tight)
                        if strips
                        else desired - shift
                    )
                    min_x = previous[:, axis].max() - cloud[:, axis].min()
                    floor = (
                        (1.0 if compact else 2.0)
                        if c in "。、"
                        else (3.0 if compact else 8.0)
                    )
                    advance = max(float(advance), float(min_x + floor))
                    if (
                        float(cdist(previous, cloud + advance * basis[axis]).min())
                        < WIDTH + 1.0
                    ):
                        advance = max(float(advance), float(min_x + WIDTH + 1.0))
                translation = (
                    advance * basis[axis] + row * (120 - 242 * axis) * basis[1 - axis]
                )
                glyphs.append(
                    {
                        "character": c,
                        "line": row + 1,
                        "source": source,
                        "sample_id": sample.sample_id
                        if source != "direct GRU"
                        else None,
                        "source_writer": sample.writer
                        if source != "direct GRU"
                        else writer,
                        "direct": diagnostic,
                        "strokes": [
                            {
                                "order": i + 1,
                                "id": f"stroke-{i + 1}",
                                "movement_donor": donor,
                                "cubics": (curve + translation).round(5).tolist(),
                                "width": [WIDTH] * 4,
                            }
                            for i, (curve, donor) in enumerate(
                                zip(curves, donors, strict=True)
                            )
                        ],
                    }
                )
                previous = cloud + advance * basis[axis]
                last_column, last_char = column, c
        if not glyphs:
            raise ValueError("Provide at least one visible character")
        return {
            "text": text,
            "style": style,
            "method": method,
            "direction": direction,
            "seed": seed,
            "layout": "compact" if compact else "optical",
            "stroke_order": "capture order, model pen events, or ordered fallback per glyph",
            "coverage": dict(Counter(g["source"] for g in glyphs)),
            "glyphs": glyphs,
        }


def spacing(char, previous, compact):
    if char in "。、」":
        return 8.0 if compact else 10.0
    if previous in "。、：":
        return 20.0 if compact else 23.0
    types = {category(char), category(previous)}
    if len(types) > 1 and types & {"latin", "digit"}:
        return 18.0 if compact else 23.0
    return 14.0 if compact else 19.0


def place_size(paths, char, axis):
    if char in PUNCT:
        size = 16.0 if char in "。、・" else 38.0
        gap = 25 if char in "。、" else 0
        if axis and char in "「」":
            return [p[:, ::-1] * [-1, 1] * size + [16, 0] for p in paths]
        return [p * size + np.eye(2)[1 - axis] * gap for p in paths]
    if axis and char == "ー":
        return [p[:, ::-1] * [1, -1] * 53 for p in paths]
    scales = {
        "kanji": EM,
        "hiragana": 69.0,
        "katakana": 71.0,
        "small": 49.0,
        "digit": 69.0,
        "latin": 71.0,
        "punct": 38.0,
    }
    size = scales[category(char)]
    return [p * size for p in paths]
