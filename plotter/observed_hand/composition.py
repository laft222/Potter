"""Assemble recorded pen trajectories in a shared Japanese page layout."""

import argparse
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..data import Reference, atomic_bytes, read_json, write_json
from ..geometry import arc_samples
from ..natural_hand.assets import acquire as acquire_fonts
from ..natural_hand.generate import Writer
from ..natural_hand.render import png, raster, svg
from ..rhythm.layout import compose as compose_layout
from . import corpus
from .engine import KANA_MARKS, Candidate, Engine, ink_density
from .expanded import (
    ALPHANUMERIC,
    acquire_uji,
    lod_expansion,
    read_uji,
    video_records,
)
from .parts import Components

MODES = ("expanded", "cells", "optical", "transformer")
KATAKANA_COMPONENTS = {
    "カ": "力",
    "ロ": "口",
    "エ": "工",
    "タ": "夕",
    "ニ": "二",
    "ハ": "八",
    "ヘ": "へ",
}


@dataclass(slots=True)
class SourceCandidate(Candidate):
    donors: dict | None = None


class Composer(Engine):
    methods = ("dictionary", "transformer")

    def __init__(self, records, reference, video, latin, neural=None):
        super().__init__(records, reference)
        self.video = {s.character: s for s in video}
        self.reference_density = lru_cache(maxsize=750)(self.density)
        self.parts = Components(reference, records)
        self.latin = defaultdict(lambda: defaultdict(list))
        for s in latin:
            if s.split == "train":
                self.latin[s.writer][s.character].append(s)
        self.latin_partners = self.select_latin_writers()
        self.neural = neural

    def density(self, char):
        key = unicodedata.normalize("NFKC", char)
        if not self.reference.has(key):
            return None
        p = corpus.normalize(
            [arc_samples(s.cubics, 22) for s in self.reference.read(key).strokes]
        )
        return ink_density(p)

    @staticmethod
    def disagreement(estimated, target):
        return (
            float(np.abs(ink_density(estimated) - target).sum())
            if target is not None
            else 0.0
        )

    def select_latin_writers(self):
        # Pick full-character-set partners once, before reading the generated text.
        scores = {}
        for writer, chars in self.latin.items():
            costs = []
            for char, captures in chars.items():
                target = self.reference_density(char)
                costs.append(
                    min(
                        self.disagreement(corpus.normalize(s.paths), target)
                        for s in captures
                    )
                )
            if len(costs) == len(ALPHANUMERIC):
                scores[writer] = float(np.mean(costs))
        if not scores:
            return {}
        ranked = sorted(scores, key=lambda w: (scores[w], w))
        return {
            w: ranked[min(i, len(ranked) - 1)]
            for i, w in enumerate(corpus.WRITERS.values())
        }

    def candidates(self, char, writer, method):
        anchor = self.reference_density(char)
        if method == "transformer" and self.neural is not None:
            predicted = self.neural.predict(char, writer)
            if predicted:
                return [
                    SourceCandidate(
                        predicted,
                        f"stroke-transformer-{ord(char):x}",
                        "Stroke Transformer",
                        writer if not ("ぁ" <= char <= "ゖ") else None,
                        0,
                    )
                ]
        latin = self.latin_partners.get(writer)
        if char in ALPHANUMERIC and latin:
            return self.rank(self.latin[latin][char], anchor)
        direct = [
            s
            for s in self.lookup[char]
            if s.source in corpus.MEASURED and s.writer in (None, writer)
        ]
        if direct:
            return self.rank(direct, anchor)
        base, *marks = unicodedata.normalize("NFD", char)
        if marks and marks[-1] in KANA_MARKS:
            options = self.accent_candidates(
                char, base, KANA_MARKS[marks[-1]], allow_structure=True
            )
            if options:
                ranked = sorted(
                    options,
                    key=lambda c: self.disagreement(corpus.normalize(c.paths), anchor),
                )
                return ranked[:3]
        s = self.video.get(char)
        if s:
            return [
                SourceCandidate(
                    corpus.normalize(s.paths), s.sample_id, s.source, None, 0
                )
            ]
        if char in KATAKANA_COMPONENTS:
            shape = KATAKANA_COMPONENTS[char]
            bases = [
                s
                for s in self.lookup[shape]
                if s.source in corpus.MEASURED and s.writer in (None, writer)
            ]
            s = (
                min(
                    bases,
                    key=lambda r: self.disagreement(corpus.normalize(r.paths), anchor),
                )
                if bases
                else self.video.get(shape)
            )
            if s:
                p = corpus.normalize(s.paths)
                if self.disagreement(p, anchor) < 0.74:
                    source = f"Katakana from {s.source}"
                    return [SourceCandidate(p, s.sample_id, source, s.writer, 0)]
        if "\u4e00" <= char <= "\u9fff":
            p, donors = self.parts.compose(char, writer)
            if donors:
                return [
                    SourceCandidate(
                        p,
                        f"measured-parts-{ord(char):x}",
                        "Recorded components",
                        writer,
                        0,
                        donors,
                    )
                ]
        return super().candidates(char, writer, "dictionary")

    def rank(self, samples, anchor):
        options = []
        for s in samples:
            normalized = self.shape.get(s.sample_id)
            if normalized is None:
                normalized = corpus.normalize(s.paths)
            cost = self.disagreement(normalized, anchor)
            options.append(
                SourceCandidate(normalized, s.sample_id, s.source, s.writer, cost)
            )
        options.sort(key=lambda c: c.cost)
        # Compete among a few structurally credible captures before applying line context.
        limit = options[0].cost + 0.12
        return [
            SourceCandidate(c.paths, c.sample_id, c.source, c.writer, c.cost * 0.6)
            for c in options[:5]
            if c.cost <= limit
        ]

    def glyph(self, char, sample, method, writer, rng):
        donors = getattr(sample, "donors", None) or {}
        return (
            sample.paths,
            sample.source,
            [donors.get(i) for i in range(len(sample.paths))],
            None,
        )

    def page(
        self,
        text,
        writer,
        rhythm_model,
        *,
        style="native",
        mode="expanded",
        direction="horizontal",
        seed=3737,
    ):
        if mode not in MODES:
            raise ValueError(f"Unknown composition mode {mode!r}")
        if mode == "transformer" and self.neural is None:
            raise ValueError("Train the Stroke Transformer first")
        method = "transformer" if mode == "transformer" else "dictionary"
        doc = super().document(text, style, method, direction, seed)
        doc["method"] = f"online-{mode}"
        doc["stroke_order"] = (
            "recorded order, reconstructed video order, predicted pen lifts, or ordered fallback per glyph"
        )
        doc["latin_partner"] = self.latin_partners.get(corpus.WRITERS[style])
        if mode != "optical":
            layout = compose_layout(
                writer.make(text, direction=direction, seed=seed),
                rhythm_model,
                "balanced",
            )
            place_in_cells(doc, layout, preserve_extent=mode == "cells")
        return doc


def place_in_cells(document, layout, *, preserve_extent=False):
    if len(document["glyphs"]) != len(layout["glyphs"]):
        raise ValueError("Different non-space glyph counts in shape and layout")
    boxes = []
    for slot in layout["glyphs"]:
        points = np.concatenate(
            [arc_samples(np.asarray(s["cubics"]), 30) for s in slot["strokes"]]
        )
        boxes.append((points.min(0), points.max(0)))
    axis = int(document.get("direction") == "vertical")
    for i, (actual, slot) in enumerate(
        zip(document["glyphs"], layout["glyphs"], strict=True)
    ):
        if (actual["line"], actual["character"]) != (slot["line"], slot["character"]):
            raise ValueError("Different writing order in shape and layout")
        ac = np.concatenate(
            [arc_samples(np.asarray(s["cubics"]), 30) for s in actual["strokes"]]
        )
        a0, a1 = ac.min(0), ac.max(0)
        b0, b1 = boxes[i]
        extent, target = np.maximum(a1 - a0, 1.0), np.maximum(b1 - b0, 1.0)
        scale = (float(target.max()) + 1.3) / float(extent.max())
        if preserve_extent:
            mid = (b0 + b1)[axis] / 2
            slots = [
                abs(float((boxes[j][0] + boxes[j][1])[axis] / 2) - mid)
                for j in (i - 1, i + 1)
                if 0 <= j < len(boxes) and layout["glyphs"][j]["line"] == slot["line"]
            ]
            if slots:
                scale = min(scale, max(8.0, 0.93 * min(slots) - 3.0) / extent[axis])
        else:
            scale = min(scale, float(np.min((target * 1.13 + 3.0) / extent)))
        for s in actual["strokes"]:
            q = (np.asarray(s["cubics"]) - (a0 + a1) / 2) * scale + (b0 + b1) / 2
            s["cubics"] = q.round(5).tolist()
    document["layout"] = (
        "shared cells with neighbor room"
        if preserve_extent
        else "existing independent line placement, new trajectories"
    )


def load_corpora(root):
    docs = root / "docs"
    source = root / "runs/observed-hand/sources"
    out = root / "runs/online-composition"
    corpus.acquire(source)
    original_lod = docs / "observed-hand-results/strokelod-xy.json"
    extra_lod = docs / "online-composition-results/strokelod-additions.json"
    old = corpus.load(source, original_lod)
    extended = [s for s in old if s.source != "StrokeLOD"] + lod_expansion(
        original_lod, extra_lod
    )
    media = out / "video-traces.json"
    if not media.is_file():
        raise ValueError(
            "Prepare video paths with python -m plotter.observed_hand.video"
        )
    video = video_records(media)
    latin = list(read_uji(acquire_uji(out / "sources")))
    return old, extended, video, latin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text")
    inputs.add_argument("--text-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--style", choices=corpus.WRITERS, default="native")
    parser.add_argument(
        "--direction", choices=("horizontal", "vertical"), default="horizontal"
    )
    parser.add_argument("--mode", choices=MODES, default="expanded")
    parser.add_argument("--seed", type=int, default=3737)
    args = parser.parse_args()
    root = Path.cwd()
    _, records, video, latin = load_corpora(root)
    assets = root / "runs/natural-hand/assets"
    acquire_fonts(assets)
    model = None
    if args.mode == "transformer":
        from .transformer import load

        model = load(root / "runs/online-composition/transformer.pt")
    text = (
        args.text
        if args.text is not None
        else args.text_file.read_text(encoding="utf-8")
    )
    with Reference(root / "data/kanjivg.zip") as reference:
        writer = Writer(
            reference, assets, read_json(root / "docs/natural-hand-results/model.json")
        )
        rhythm = read_json(root / "docs/paragraph-rhythm-results/rhythm-model.json")
        page = Composer(records, reference, video, latin, model).page(
            text,
            writer,
            rhythm,
            style=args.style,
            direction=args.direction,
            mode=args.mode,
            seed=args.seed,
        )
    write_json(args.output.with_suffix(".json"), page)
    png(raster(page, 0.83), args.output.with_suffix(".png"))
    atomic_bytes(args.output.with_suffix(".svg"), svg(page).encode())
    atomic_bytes(
        args.output.with_name(args.output.stem + "-center.svg"),
        svg(page, centerlines=True).encode(),
    )


if __name__ == "__main__":
    main()
