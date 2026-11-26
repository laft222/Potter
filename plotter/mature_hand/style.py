"""Build one stable pen style from recorded exemplars and constrained gestures."""

import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.spatial.distance import cdist

from ..observed_hand.composition import Composer
from ..observed_hand.corpus import (
    WRITERS,
    acquire,
    clean,
    normalize,
    read_tegaki,
    read_tomoe,
    resample,
)
from ..observed_hand.engine import Candidate, Engine
from ..observed_hand.expanded import lod_expansion, video_records
from .components import ComponentSpacing
from .motor import Habits, length, refine, sample_glyph

STYLE_WRITER = WRITERS["native"]
STAGES = ("raw", "base", "habits", "mature", "varied")
SMALL_KANA = dict(zip("ぁぃぅぇぉっゃゅょゎ", "あいうえおつやゆよわ", strict=True))


@dataclass(frozen=True)
class Glyphs:
    raw: Candidate
    base: Candidate
    candidates: tuple
    size: float


def shape_distance(a, b):
    """Compare matching ordinal strokes in a shared isotropic frame."""
    if len(a) != len(b) or any(x.shape != y.shape for x, y in zip(a, b, strict=True)):
        return float("inf")
    return float(
        np.mean(
            [np.linalg.norm(p - q, axis=1).mean() for p, q in zip(a, b, strict=True)]
        )
    )


def choose_medoid(rows, habits=None, *, bias=0.38):
    if not rows:
        raise ValueError("At least one capture is required")
    counts = Counter(len(r.paths) for r in rows)
    mode, _ = counts.most_common(1)[0]
    rows = [r for r in rows if len(r.paths) == mode]
    samples = [sample_glyph(r.paths) for r in rows]
    score = np.zeros(len(rows))
    for i, a in enumerate(samples):
        values = [shape_distance(a, b) for b in samples]
        robust = np.asarray([min(v, 0.32) for v in values])
        score[i] = 0.55 * robust.mean() + 0.45 * np.median(robust)
        if habits is not None:
            score[i] += bias * min(habits.mismatch(rows[i].paths), 0.24)
    index = int(score.argmin())
    key = rows[index]
    nearby = tuple(
        r
        for j, r in enumerate(rows)
        if j != index and shape_distance(samples[index], samples[j]) < 0.14
    )
    return key, nearby


def source_frames(root):
    docs = root / "docs"
    source = root / "runs/observed-hand/sources"
    acquire(source)
    tegaki = read_tegaki(source / "tegaki.tar.gz")
    observer = lod_expansion(
        docs / "observed-hand-results/strokelod-xy.json",
        docs / "online-composition-results/strokelod-additions.json",
    )
    variants = root / "runs/online-composition/video-traces.json"
    if not variants.exists():
        raise ValueError(
            "Prepare the Kanji alive archive with python -m plotter.observed_hand.video"
        )
    return [*tegaki, *observer, *read_tomoe(source / "tomoe.tdic")], video_records(
        variants
    )


class Book:
    def __init__(self, reference, records, video):
        self.composer = Composer(records, reference, video, [])
        self.rows = defaultdict(list)
        self.raw_sizes = {}
        motion_paths = []
        # The shared pen rules are fitted to the same identified native writer.
        for sample in records:
            if sample.split != "train" or sample.writer not in {None, STYLE_WRITER}:
                continue
            xy = normalize(sample.paths)
            self.rows[sample.character].append(
                Candidate(xy, sample.sample_id, sample.source, sample.writer, 0)
            )
            if sample.writer == STYLE_WRITER:
                self.raw_sizes[sample.sample_id] = float(
                    np.ptp(np.concatenate(sample.paths), axis=0).max()
                )
                motion_paths.extend(xy)
        self.habits = Habits(motion_paths)
        self.components = ComponentSpacing(
            reference,
            [r for r in records if r.split == "train" and r.writer == STYLE_WRITER],
        )
        self.scale_center = (
            float(np.median(list(self.raw_sizes.values()))) if self.raw_sizes else 1.0
        )
        self.lookup = lru_cache(maxsize=512)(self.estimate)
        self.shape = lru_cache(maxsize=1024)(self.transform)

    def estimate(self, char):
        samples = self.rows[char]
        if not samples:
            if char in SMALL_KANA:
                source = self.lookup(SMALL_KANA[char])
                return replace(
                    source,
                    raw=replace(source.raw, source="Recorded small kana"),
                    base=replace(source.base, source="Recorded small kana"),
                )
            base, *marks = unicodedata.normalize("NFD", char)
            if marks and marks[-1] in {"\u3099", "\u309a"}:
                candidates = self.composer.accent_candidates(
                    char, base, 2 if marks[-1] == "\u3099" else 1, allow_structure=True
                )
                plain = self.lookup(base)
                locked = next(
                    (s for s in candidates if s.sample_id == plain.base.sample_id), None
                )
                if locked is not None:
                    return Glyphs(locked, locked, (), plain.size)
            candidate = self.composer.candidates(char, STYLE_WRITER, "dictionary")[0]
            return Glyphs(candidate, candidate, (), 1.0)
        # Do not add another known writer's character to this dictionary fit.
        own = [s for s in samples if s.writer == STYLE_WRITER]
        cohort = own or samples
        representative, close = choose_medoid(cohort, self.habits)
        if own:
            size = float(
                np.clip(
                    np.median([self.raw_sizes[s.sample_id] for s in own])
                    / self.scale_center,
                    0.86,
                    1.10,
                )
            )
        else:
            size = 1.0
        return Glyphs(cohort[0], representative, close, size)

    def transform(self, char, stage, effort):
        glyph = self.lookup(char)
        shape = glyph.raw if stage == "raw" else glyph.base
        paths = shape.paths
        audit = {"iterations": 0, "trims": 0, "component_fit": False}
        if stage in {"habits", "mature", "varied"} and shape.source not in {
            "KanjiVG fallback",
            "symbol",
        }:
            paths = self.habits.apply(paths)
            paths, fitted = self.components.apply(char, paths)
            audit["component_fit"] = fitted
            if stage in {"mature", "varied"}:
                paths, details = refine(paths, effort)
                audit.update(details)
        return tuple(p * glyph.size for p in paths), audit

    def make(
        self,
        text,
        *,
        stage="mature",
        variation=0.0,
        effort=1.0,
        seed=1540,
        direction="horizontal",
    ):
        if stage not in STAGES or not np.isfinite(effort) or effort < 0:
            raise ValueError("Unknown mature stage or invalid effort")
        if not np.isfinite(variation) or not 0 <= variation <= 0.55:
            raise ValueError("Variation must be in [0, 0.55]")
        if stage != "varied" and variation:
            raise ValueError("Use the varied stage for observed variation")
        current = Page(self, effort, variation, seed)
        document = current.document(
            text, style="native", method=stage, seed=seed, direction=direction
        )
        document["style"] = "mature-native"
        document["pen_model"] = {
            "source_writer": STYLE_WRITER,
            "stability": "observed medoid",
            "controlled_effort": effort,
            "observed_variation": variation,
        }
        return document


class Page(Engine):
    # Reuse the existing pen-up placement, punctuation, ordered export and spacing.
    methods = STAGES

    def __init__(self, book, effort, amount, seed):
        self.book = book
        self.effort = effort
        self.amount = amount
        self.page_phase = (
            float(np.random.default_rng(seed ^ 4929).uniform(0.74, 1.0))
            if amount
            else 0.0
        )

    def candidates(self, char, writer, method):
        glyph = self.book.lookup(char)
        return [glyph.raw if method == "raw" else glyph.base]

    def glyph(self, char, candidate, method, writer, rng):
        paths, audit = self.book.shape(char, method, self.effort)
        audit = audit.copy()
        glyph = self.book.lookup(char)
        if method == "varied" and self.amount and glyph.candidates:
            alternate = glyph.candidates[int(rng.integers(len(glyph.candidates)))]
            base = sample_glyph(glyph.base.paths)
            donor = sample_glyph(alternate.paths)
            resampled = sample_glyph(paths)
            result = []
            for p, a, b in zip(resampled, base, donor, strict=True):
                if len(p) != len(a) or a.shape != b.shape:
                    result.append(p)
                    continue
                field = (b - a) * self.amount * self.page_phase * glyph.size
                bound = np.maximum(1, np.linalg.norm(field, axis=1) / 0.026)
                result.append(clean(p + field / bound[:, None]))
            audit["variation_sample"] = alternate.sample_id
            paths = tuple(result)
        donors = getattr(candidate, "donors", None) or {}
        return (
            paths,
            candidate.source,
            [donors.get(i) for i in range(len(paths))],
            audit,
        )


def maximum_displacement(a, b):
    if len(a) != len(b):
        return float("inf")
    distances = [
        cdist(resample(x, 97), resample(y, 97)) for x, y in zip(a, b, strict=True)
    ]
    return max(max(float(d.min(0).max()), float(d.min(1).max())) for d in distances)


def stroke_length(paths):
    return float(sum(map(length, paths)))
