"""Space handwriting with distinct component, character and bunsetsu controls."""

import tomllib
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np

from ..designed_hand import page as base_page
from ..designed_hand.kana import PUNCTUATION
from ..designed_hand.model import Glyph, Part
from ..geometry import arc_samples
from ..natural_hand.generate import ALIASES
from ..phase25.layout import optical_distance
from .glyphs import STYLES, Settings, weights


@dataclass(frozen=True)
class Layout:
    parser: str = "ginza"
    phrase_gap: float = 3.5
    within_gap: float = 13.0
    minimum_clearance: float = 6.8
    line_pitch: float = 122.0


def configuration(path):
    with Path(path).open("rb") as stream:
        loaded = tomllib.load(stream)
    shaping = loaded["shaping"].copy()
    style = shaping.pop("style")
    if style not in STYLES:
        raise ValueError(f"Unknown style {style!r}")
    return (
        Settings(**shaping),
        Layout(**loaded["layout"]),
        style,
        Path(loaded["experiment"]["output"]),
    )


@lru_cache(maxsize=1)
def ginza_model():
    try:
        import ginza
        import spacy

        nlp = spacy.load("ja_ginza", exclude=["compound_splitter"])
    except (ImportError, OSError) as exc:
        raise ValueError("Install the Phase 3.12 extra or select --parser off") from exc
    return nlp, ginza.bunsetu_spans


@lru_cache(maxsize=256)
def bunsetsu(line, parser):
    if parser == "off":
        return ()
    if parser != "ginza":
        raise ValueError(f"Unknown bunsetsu parser {parser!r}")
    nlp, spans = ginza_model()
    return tuple(
        (span.start_char, span.end_char)
        for span in spans(nlp(line))
        if any(c.isalnum() for c in span.text)
    )


def cloud(strokes):
    return np.concatenate([arc_samples(np.asarray(s["cubics"]), 27) for s in strokes])


def part_ranges(glyph):
    cursor = 0
    for part in glyph.parts:
        end = cursor + len(part.curves)
        yield part, slice(cursor, end)
        cursor = end


def describe(hand, glyph):
    char = glyph["character"]
    joined = hand.style == "quick" or glyph["variant"] == "running"
    resolved, edits, trimmed = hand.plan(char, "learned", joined)
    curves = [np.asarray(s["cubics"]) for s in glyph["strokes"]]
    placed = Glyph(
        tuple(
            Part(part.name, part.role, tuple(curves[sl]), part.authored)
            for part, sl in part_ranges(resolved)
        ),
        resolved.source,
        resolved.variant,
    )
    if len(placed.curves) != len(curves):
        raise RuntimeError("Stroke metadata differs from the placed paths")
    profile = weights(placed, hand.config)
    for score, stroke in zip(profile, glyph["strokes"], strict=True):
        stroke["salience"] = round(score.score, 5)
        stroke["protected"] = score.protected
    return edits, trimmed, profile


def place(ink, slots, spans, layout, axis):
    active = {
        i: k for k, (begin, end) in enumerate(spans, 1) for i in range(begin, end)
    }
    prior = None
    result = []
    along = np.eye(2)[axis]
    for (index, char), glyph in zip(slots, ink, strict=True):
        samples = cloud(glyph["strokes"])
        group = active.get(index)
        boundary = False
        shift = 0.0
        if prior is not None:
            old_i, old_char, old_group, old_samples = prior
            spaces = index - old_i - 1
            boundary = (
                not spaces
                and group is not None
                and old_group is not None
                and old_group != group
                and char not in PUNCTUATION
                and old_char not in PUNCTUATION
            )
            if char in PUNCTUATION:
                target = 9.0
            elif old_char in PUNCTUATION:
                target = 22.0
            else:
                target = layout.within_gap
            target += 32.0 * spaces
            optical, tight, strips = optical_distance(
                old_samples, samples, axis, strip=5
            )
            bounding = old_samples[:, axis].max() - samples[:, axis].min()
            shift = max(
                target - optical, bounding + max(4.9, layout.minimum_clearance - 1.0)
            )
            if strips:
                shift = max(shift, layout.minimum_clearance - tight)
            if boundary:
                shift += layout.phrase_gap
            samples = samples + shift * along
            result.append(
                {
                    "left": old_char,
                    "right": char,
                    "boundary": boundary,
                    "punctuation": char in PUNCTUATION or old_char in PUNCTUATION,
                    "space": spaces,
                    "optical_gap": float(optical + shift),
                    "bbox_gap": float(shift - bounding),
                    "character_index": index,
                }
            )
        for stroke in glyph["strokes"]:
            stroke["cubics"] = (
                (np.asarray(stroke["cubics"]) + shift * along).round(5).tolist()
            )
        glyph["bunsetsu"] = group
        glyph["boundary_before"] = boundary
        prior = index, char, group, samples
    return result


def document(hand, text, layout, *, direction="horizontal", uniform=False):
    # Reuse Phase 3.11 stroke export and its context-dependent kana modes.
    # Deliberate character-to-character ink links remain a separate 3.11 mode.
    policy = {"neat": "separate", "fluent": "context", "quick": "running"}[hand.style]
    ink = base_page.document(
        hand, text, direction=direction, policy=policy, uniform=uniform
    )
    lines = unicodedata.normalize("NFC", text).translate(ALIASES).splitlines()
    axis = int(direction == "vertical")
    across = np.eye(2)[1 - axis] * (1 if axis == 0 else -1)
    spacing = []
    partitions = []
    for line_no, group in groupby(ink["glyphs"], key=lambda g: g["line"]):
        line = lines[line_no - 1]
        glyphs = list(group)
        slots = [(i, char) for i, char in enumerate(line) if not char.isspace()]
        spans = bunsetsu(line, layout.parser)
        partitions.append({"line": line_no, "text": line, "spans": spans})
        for glyph in glyphs:
            edits, trimmed, profile = describe(hand, glyph)
            glyph["role_changes"] = edits
            glyph["trimmed_details"] = trimmed
            delta = (
                (line_no - 1)
                * (layout.line_pitch - (119 if axis == 0 else 125))
                * across
            )
            for value, stroke in zip(profile, glyph["strokes"], strict=True):
                stroke["cubics"] = (
                    (np.asarray(stroke["cubics"]) + delta).round(5).tolist()
                )
                if not uniform:
                    # Strength follows estimated structural support, with a distinct taper
                    # on the quick outer sweep. These widths describe drawn ink only.
                    strength = 0.90 + 0.21 * value.score
                    factors = (
                        [1, 1, 0.97, 0.89] if hand.style == "quick" else [1, 1, 1, 1]
                    )
                    stroke["width"] = [
                        round(w * strength * f, 3)
                        for w, f in zip(stroke["width"], factors, strict=True)
                    ]
        spacing.extend(
            dict(row, line=line_no) for row in place(glyphs, slots, spans, layout, axis)
        )
    ink.update(
        style=hand.style,
        phase="3.12",
        parser=layout.parser,
        bunsetsu=partitions,
        spacing=spacing,
    )
    return ink
