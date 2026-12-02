"""Use the Phase 3.12 hand for local shapes, then reflow onto physical paper."""

import re
import unicodedata
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import pairwise
from threading import Lock

import numpy as np

from ..designed_hand.kana import PUNCTUATION
from ..designed_hand.page import cell, choose, record
from ..geometry import arc_samples
from ..natural_hand.generate import ALIASES
from ..phase25.layout import optical_distance
from ..phase312.glyphs import Hand, Settings, weights
from ..phase312.page import bunsetsu

KANJI = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af々]")
KANA = re.compile(r"[\u3040-\u30ff]")
PARTICLE = re.compile(
    r"[一-龯ぁ-ゖァ-ヺ](?:には|では|から|まで|より|だけ|など|[はがをにへとでのも])(?=[一-龯ァ-ヺ]|[ぁ-ゖ]{2})"
)
WIDTH_ALIASES = ALIASES | {
    code: code - 0xFEE0
    for start, end in ((0xFF21, 0xFF3A), (0xFF41, 0xFF5A))
    for code in range(start, end + 1)
}
LEAD_PROHIBITED = (
    "、。，．・：；！？)]｝」』】〉》〕）］ーぁぃぅぇぉっゃゅょァィゥェォッャュョ"
)
TAIL_PROHIBITED = "([｛「『【〈《〔（［"
FLOW_KEYS = (
    "paper",
    "width",
    "height",
    "direction",
    "size",
    "top",
    "right",
    "bottom",
    "left",
    "letter_gap",
    "line_gap",
    "phrase_gap",
    "parser",
    "style",
    "glyph_engine",
    "neatness",
    "slant",
    "simplification",
    "variation",
    "kanji_scale",
    "kana_scale",
    "seed",
)


def translated(text):
    return unicodedata.normalize(
        "NFC", text.replace("\r\n", "\n").replace("\r", "\n")
    ).translate(WIDTH_ALIASES)


def shape_strokes(glyph, profile, quick):
    result = []
    for index, part in enumerate(glyph.parts):
        for curve in part.curves:
            row = record(curve, 0, len(result) + 1, part.name)
            score = profile[len(result)]
            taper = [1, 1, 0.97, 0.89] if quick else [1, 1, 1, 1]
            row["width"] = [
                round(w * (0.90 + 0.21 * score.score) * t, 3)
                for w, t in zip(row["width"], taper, strict=True)
            ]
            row.update(
                part=index, protected=score.protected, salience=round(score.score, 5)
            )
            result.append(row)
    return result


class Phase312:
    """Shape engine adapter. The page composer only depends on shape_line and provenance."""

    version = "phase3.12-studio/1"

    def __init__(self, reference):
        self.reference = reference
        self.provenance = reference.source
        self._parser_lock = Lock()
        self.hand = lru_cache(maxsize=18)(self.make_hand)
        self.supported = lru_cache(maxsize=8192)(self.is_supported)
        self.shape = lru_cache(maxsize=4096)(self.make_shape)
        self.context = lru_cache(maxsize=192)(self.context_shapes)

    def make_hand(self, style, simplify):
        return Hand(
            self.reference, style, replace(Settings(), max_detail_trim=simplify)
        )

    def is_supported(self, char):
        if self.reference.has(char) or char in PUNCTUATION:
            return True
        try:
            self.hand("fluent", 0.16).glyph(char)
        except ValueError:
            return False
        return True

    def boundaries(self, line, parser):
        if parser == "light":
            return {m.end() for m in PARTICLE.finditer(line)} | {
                m.end() for m in re.finditer(r"[、，,：；]", line)
            }
        if parser == "ginza":
            with self._parser_lock:
                return {start for start, _ in bunsetsu(line, parser) if start}
        return set()

    def make_shape(self, char, style, simplify, variant):
        hand = self.hand(style, simplify)
        if variant == "baseline":
            hand = getattr(hand, "baseline", hand)
        glyph = cell(
            char,
            hand.glyph(
                char,
                "reference" if variant == "reference" else "learned",
                variant == "running",
            ),
            0,
        ).glyph
        strokes = shape_strokes(glyph, weights(glyph, hand.config), style == "quick")
        return glyph, strokes

    def context_shapes(self, safe, style, simplify, axis):
        hand = self.hand(style, simplify)
        policy = {"neat": "separate", "fluent": "context", "quick": "running"}[style]
        options = choose(safe, hand, "learned", policy == "context", axis, policy)
        result = []
        for (_, char), current in zip(safe, options, strict=True):
            glyph = current.glyph
            original = hand.glyph(char, "learned", glyph.variant == "running")
            profile = weights(original, hand.config)
            if len(profile) != len(glyph.curves):
                profile = weights(glyph, hand.config)
            result.append((glyph, shape_strokes(glyph, profile, style == "quick")))
        return result

    def shape_line(self, line, settings, edited, offset, check):
        axis = int(settings["direction"] == "vertical")
        style = settings["style"]
        simplify = settings["simplification"]
        slots = [(i, char) for i, char in enumerate(line) if not char.isspace()]
        if not slots:
            return
        for start in range(0, len(slots), 64):
            check()
            block = slots[start : start + 64]
            zero = block[0][0]
            safe = tuple(
                (i - zero, char if self.supported(char) else "口") for i, char in block
            )
            selected = self.context(safe, style, simplify, axis)
            for (i, char), (glyph, original) in zip(block, selected, strict=True):
                source_index = offset + i
                edit = edited(source_index, char)
                alt = edit.get("alt", "hand")
                chosen_style = alt if alt in ("neat", "fluent", "quick") else style
                strokes = []
                if self.supported(char):
                    if alt == "hand":
                        strokes = original
                    elif (
                        alt != "reference"
                        or self.reference.has(char)
                        or char in PUNCTUATION
                    ):
                        mode = (
                            alt
                            if alt in {"reference", "baseline"}
                            else ("running" if alt != "neat" else "separate")
                        )
                        glyph, strokes = self.shape(char, chosen_style, simplify, mode)
                parts = (
                    [
                        {"name": p.name, "role": p.role, "authored": p.authored}
                        for p in glyph.parts
                    ]
                    if strokes
                    else []
                )
                source = glyph.source if strokes else "unsupported"
                expected = parts
                if "strokes" in edit:
                    source = "edited"
                    strokes = [
                        {
                            **record(
                                np.asarray(row["cubics"]), 0, j + 1, row["component"]
                            ),
                            "part": row["part"],
                        }
                        for j, row in enumerate(edit["strokes"])
                    ]
                    parts = [
                        {
                            "name": row["component"],
                            "role": "",
                            "authored": True,
                            "id": group,
                        }
                        for group, row in {
                            row["part"]: row for row in edit["strokes"]
                        }.items()
                    ]
                strokes, split = separated(strokes)
                yield {
                    "source_split": split,
                    "index": source_index,
                    "character": char,
                    "source": source,
                    "style": chosen_style,
                    "alt": alt,
                    "variant": glyph.variant,
                    "components": parts,
                    "expected": expected,
                    "strokes": strokes,
                }



class Phase70(Phase312):
    version = "phase7.0-studio/1"

    def make_hand(self, style, simplify):
        from ..phase70.hand import Hand as StructureHand

        return StructureHand(self.reference, style, replace(Settings(), max_detail_trim=simplify))

    def shape_line(self, line, settings, edited, offset, check):
        for slot in super().shape_line(line, settings, edited, offset, check):
            if slot["source"] not in {"unsupported", "edited"} and slot["alt"] not in {"reference", "baseline"}:
                hand = self.hand(slot["style"], settings["simplification"])
                _, decisions = hand.plan(slot["character"], "learned", slot["variant"] == "running")
                slot["component_decisions"] = [asdict(d) for d in decisions]
            yield slot

class Phase80(Phase70):
    version = "phase8.0-studio/1"

    def __init__(self, reference):
        super().__init__(reference)
        self.stroke_tags = lru_cache(maxsize=4096)(self.read_stroke_tags)

    def read_stroke_tags(self, char):
        if not self.reference.has(char):
            return ()
        return tuple(stroke.kind for stroke in self.reference.read(char).strokes)

    def shape_line(self, line, settings, edited, offset, check):
        from ..phase80.plan import build

        for slot in super().shape_line(line, settings, edited, offset, check):
            yield build(slot, self.stroke_tags(slot["character"]), settings)


class Phase81(Phase80):
    version = "phase8.1-studio/1"

    def shape_line(self, line, settings, edited, offset, check):
        from ..phase81.shape import plan_slot

        boundaries = self.boundaries(line, settings["parser"]) if line.strip() else set()
        for slot in super().shape_line(line, settings, edited, offset, check):
            yield plan_slot(slot, settings, slot["index"] - offset in boundaries)


class Phase90(Phase80):
    version = "phase9.0-studio/1"

    def shape_line(self, line, settings, edited, offset, check):
        from ..phase90.glyphs import select

        boundaries = self.boundaries(line, settings["parser"]) if line.strip() else set()
        for slot in Phase70.shape_line(self, line, settings, edited, offset, check):
            yield select(self, slot, settings, slot["index"] - offset in boundaries)


def separated(strokes):
    # Some imported reference paths contain separate SVG subpaths within one
    # stroke record. Lift explicitly between them instead of drawing across a gap.
    if all(
        all(
            np.linalg.norm(np.subtract(a[-1], b[0])) <= 0.00005
            for a, b in pairwise(s["cubics"])
        )
        for s in strokes
    ):
        return strokes, False
    output = []
    for s in strokes:
        c = np.asarray(s["cubics"])
        seams = (
            np.flatnonzero(np.linalg.norm(c[1:, 0] - c[:-1, -1], axis=1) > 0.00005) + 1
        )
        for segment in np.split(c, seams):
            k = len(output) + 1
            output.append(
                {**s, "order": k, "id": f"stroke-{k}", "cubics": segment.tolist()}
            )
    return output, True


def local_shape(slot, settings):
    source = slot.get("source_study", {})
    if source.get("engine") == "phase10.0" and "fallback" not in source:
        settings = settings | {"slant": 0, "neatness": 1, "variation": 0,
                               "kanji_scale": 1, "kana_scale": 1}
    char = slot["character"]
    axis = int(settings["direction"] == "vertical")
    angle = settings["slant"]
    neatness = settings["neatness"]
    size = settings["size"]
    ratio = (
        settings["kanji_scale"]
        if KANJI.fullmatch(char)
        else settings["kana_scale"]
        if KANA.fullmatch(char)
        else 1
    )
    rotate = 0.0
    offset = np.zeros(2)
    if settings["variation"]:
        rng = np.random.default_rng([settings["seed"], slot["index"]])
        strength = settings["variation"]
        ratio *= 1 + strength * rng.uniform(-0.24, 0.24)
        rotate += strength * rng.uniform(-0.28, 0.28)
        offset[1 - axis] += strength * rng.uniform(-size * 0.22, size * 0.22)
    if axis and char in "ー―─（）()［］[]「」『』【】〈〉《》":
        rotate += np.pi / 2
    # Control steadiness by its vertical shear and degree of compression. Style
    # selection above continues to control the actual Phase 3.12 stroke variants.
    shear = np.tan(np.radians(angle + 2.4 * (neatness - 1)))
    matrix = np.array(
        [[np.cos(rotate), -np.sin(rotate)], [np.sin(rotate), np.cos(rotate)]]
    )
    matrix = matrix @ np.array([[1.0, shear], [0.0, 1.0 - 0.028 * (1 - neatness)]])
    origin = np.array([50.0, 50.0])
    center = origin * size / 100
    paths, samples = [], []
    for stroke in slot["strokes"]:
        c = np.asarray(stroke["cubics"])
        p = ((c - origin) @ matrix.T) * (size * ratio / 100) + center + offset
        paths.append(p)
        samples.append(arc_samples(p, 19))
    if not paths:
        return (
            paths,
            np.array([size * 0.12, size * 0.12]),
            np.array([size * 0.88, size * 0.88]),
            None,
        )
    cloud = np.concatenate(samples)
    return paths, cloud.min(0), cloud.max(0), cloud


def paginate(engine, project, check):
    cfg = project["settings"]
    text = translated(project["text"])
    occurrences, library = project["occurrences"], project["library"]
    mode = cfg.get("layout_mode", "auto")
    if mode == "auto":
        mode = "integrated" if cfg["glyph_engine"] in {"phase90", "phase100"} else "bounds"
    axis = int(cfg["direction"] == "vertical")
    em = cfg["size"]
    starts = np.array([cfg["left"], cfg["top"]])
    limits = np.array([cfg["width"] - cfg["right"], cfg["height"] - cfg["bottom"]])
    pitch = em + cfg["line_gap"]
    pages = [[]]
    row = 0
    flow_limit = limits[axis] - starts[axis]
    rows = max(1, int((limits[1 - axis] - starts[1 - axis] - em) // pitch) + 1)

    def edit(index, char):
        specific = occurrences.get(str(index), {})
        return specific if specific.get("character") == char else library.get(char, {})

    def next_row():
        nonlocal row
        row += 1
        if row == rows:
            if len(pages) == 200:
                raise ValueError("200ページを超えました。文章を分けてください。")
            pages.append([])
            row = 0

    def write_line(staged, capacity):
        if not staged:
            return
        after = None
        prior_index = -1
        cursor = 0.0
        buffer = []

        def place_line():
            forward = starts[axis]
            insert_at = (
                limits[0] - em - row * pitch if axis else starts[1] + row * pitch
            )
            for slot, local, lo, hi, before, _ in buffer:
                forward += before
                move = np.zeros(2)
                move[axis] = forward - lo[axis]
                move[1 - axis] = insert_at
                forward += hi[axis] - lo[axis]
                page_strokes = [
                    {**stroke, "cubics": ((p + move) * 10).round(5).tolist()}
                    for p, stroke in zip(local, slot["strokes"], strict=True)
                ]
                pages[-1].append(
                    {
                        **slot,
                        "strokes": page_strokes,
                        "local": slot["strokes"],
                        "box_mm": [*(lo + move).round(5), *(hi + move).round(5)],
                        "line": row + 1,
                    }
                )

        for slot, position, phrase_start in staged:
            check()
            local, lo, hi, samples = local_shape(slot, cfg)
            span = hi[axis] - lo[axis]
            char = slot["character"]
            gap = cfg["letter_gap"] if buffer else 0.0
            if buffer and char in PUNCTUATION:
                gap *= 0.68
            if buffer and (after in TAIL_PROHIBITED or char in LEAD_PROHIBITED):
                gap *= 0.85
            if buffer and samples is not None and buffer[-1][5] is not None:
                prior = buffer[-1]
                old_max = prior[3][axis]
                optical, tight, strips = optical_distance(
                    prior[5], samples, axis, strip=em * 0.05
                )
                raw_gap = lo[axis] - old_max
                if strips:
                    gap = max(
                        gap - (optical - raw_gap),
                        gap * 0.47,
                        gap * 0.60 - (tight - raw_gap),
                    )
            if buffer and phrase_start:
                gap += cfg["phrase_gap"]
            gap += max(0, position - prior_index - 1) * em * 0.32
            if buffer and cursor + gap + span > capacity:
                move_last = len(buffer) > 1 and (
                    char in LEAD_PROHIBITED or after in TAIL_PROHIBITED
                )
                back = buffer.pop() if move_last else None
                place_line()
                next_row()
                buffer = [(*back[:4], 0.0, back[5])] if back else []
                cursor = (back[3][axis] - back[2][axis]) if back else 0
                gap = cfg["letter_gap"] if back else 0.0
                if cursor + gap + span > capacity and back:
                    place_line()
                    next_row()
                    buffer = []
                    cursor = gap = 0.0
            gap = min(gap, max(0.0, capacity - span)) if not buffer else gap
            buffer.append((slot, local, lo, hi, gap, samples))
            cursor += gap + span
            after, prior_index = char, position
        place_line()

    offset = 0
    for line_no, line in enumerate(text.split("\n")):
        check()
        if line_no:
            next_row()
        spans = engine.boundaries(line, cfg["parser"]) if line.strip() else set()
        items = []
        for slot in engine.shape_line(line, cfg, edit, offset, check):
            i = slot["index"] - offset
            items.append((slot, i, i in spans))
        if mode == "bounds":
            write_line(items, flow_limit)
        else:
            from ..phase90.spacing import write_line as compose

            compose(items, cfg, starts, limits, flow_limit, local_shape,
                    project.get("placements", {}), mode, lambda: row,
                    lambda: pages[-1], next_row, check)
        offset += len(line) + 1
    return [
        {
            "text": text,
            "style": cfg["style"],
            "direction": cfg["direction"],
            "phase": "5.0",
            "frame_units": [[0, 0], [cfg["width"] * 10, cfg["height"] * 10]],
            "glyphs": glyphs,
            "page": index + 1,
            "page_count": len(pages),
        }
        for index, glyphs in enumerate(pages)
    ]
