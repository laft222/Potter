"""Reproducible letter geometry using a Phase 1.3 stroke checkpoint."""
import numpy as np

from ..data import digest, glyph_code, read_json, write_json
from ..geometry import CELL, evaluate, sample_times
from ..phase12.curves import (
    LABEL_SIZE,
    new_quality_issues,
    quality_signature,
    valid_variant,
)
from ..phase12.model import curves_from_labels, variant
from ..phase12.outputs import kana_text, stroke_record
from .selection import interpolate

MARGIN = 34.
LINE_HEIGHT = 115.
DEFAULT_STRENGTH = .44


def read_model(path):
    model = read_json(path)
    if model.get("kind") != "kana-letter-model" or model.get("schema_version") != 1:
        raise ValueError("Expected a Phase 1.3 letter model")
    if not model.get("characters"):
        raise ValueError("Letter checkpoint has no supported kana")
    return model


def glyph_curves(model, character, method="chosen"):
    record = model["characters"][character]
    actual = record["method"] if method == "chosen" else method
    if actual not in record["curves"]:
        raise ValueError(f"{method} is unavailable for {character} in {model['writer']}")
    return [np.asarray(c, dtype=float) for c in record["curves"][actual]], actual


def curve_bounds(curves):
    points = np.concatenate([evaluate(c, sample_times(c, .65)) for c in curves])
    return np.array([points.min(axis=0), points.max(axis=0)])


def varied_curves(glyph, base, distribution, seed, number, strength, ordinal, *, guard=True):
    if not number or not strength:
        return base, 0.
    null_shape = np.zeros((len(glyph.strokes), LABEL_SIZE))
    neutral = curves_from_labels(glyph, null_shape)
    variation, _ = variant(glyph, null_shape, distribution, seed, number,
                           strength=strength, occurrence=ordinal, guard=False)
    rng = np.random.default_rng(np.random.SeedSequence([seed, number, ordinal, 3107]))
    size, ratio, incline, lift = np.clip(rng.normal(size=4), -2, 2)
    transform = np.array([[1 + strength*(.025*size + .014*ratio), 0.],
                          [strength*.016*incline, 1 + strength*(.025*size - .014*ratio)]])
    center = curve_bounds(base).mean(axis=0)
    displacement = [(c-center) @ transform + center + [0., strength*.9*lift] + v-n
                    for c, v, n in zip(base, variation, neutral, strict=True)]
    if not guard:
        return displacement, 1.
    signature = quality_signature(base)
    for amount in (1., .72, .48, .28, .14):
        candidate = interpolate(base, displacement, amount)
        if valid_variant(signature, quality_signature(candidate)):
            return candidate, amount
    return base, 0.


def tokens(text, columns):
    row, col = 0, 0
    for char in text:
        if char == "\n":
            row, col = row + 1, 0
        else:
            if col == columns:
                row, col = row + 1, 0
            yield row, col, char
            col += 1


def compose(text, glyphs, model, model_hash, seed, number, strength, columns, method="chosen", *,
            text_validator=kana_text, curve_provider=None):
    text = text_validator(text)
    unsupported = (set(text) - {" ", "　", "\n"}) - model["characters"].keys()
    if curve_provider is None and unsupported:
        raise ValueError("Missing kana in letter checkpoint: " + "".join(sorted(unsupported)))
    lines = {}
    for line, col, char in tokens(text, columns):
        lines.setdefault(line, []).append((col, char))
    all_curves, glyph_rows, events = [], [], []
    widest = 0.
    for line, chars in lines.items():
        pen, last_right = MARGIN, 0.
        rng = np.random.default_rng(np.random.SeedSequence([seed, number, line, 13]))
        jitter = strength if number else 0.
        line_offset = jitter * 1.3 * np.clip(rng.normal(), -2, 2)
        spacing = jitter * 1.2 * np.clip(rng.normal(), -2, 2)
        for col, char in chars:
            if char in {" ", "　"}:
                pen += 41 if char == " " else 76
                continue
            index = len(glyph_rows)
            glyph = glyphs[char]
            if curve_provider is None:
                base, selected = glyph_curves(model, char, method)
                local, amount = varied_curves(glyph, base, model["variation"], seed, number, strength, index)
            else:
                base, local, amount, selected = curve_provider(glyph, index)
            bounds = curve_bounds(local)
            width = bounds[1, 0] - bounds[0, 0]
            step = np.clip(.73*width + 29., 50., 104.)
            padding = (step-width)*.5
            left = max(pen + padding, last_right + 9.)
            y = MARGIN + line*LINE_HEIGHT + line_offset + jitter*1.55*np.clip(rng.normal(), -2, 2)
            offset = np.array([left-bounds[0, 0], y])
            curves = [c+offset for c in local]
            strokes = [stroke_record(stroke, curve, i) for i, (stroke, curve) in
                       enumerate(zip(glyph.strokes, curves, strict=True), 1)]
            for stroke in strokes:
                identity = {"glyph_index": index, "stroke_id": stroke["stroke_id"]}
                events.extend([{**identity, "action": "move", "pen_state": "up", "position": stroke["start"]},
                               {**identity, "action": "lower", "pen_state": "down", "position": stroke["start"]},
                               {**identity, "action": "trace_curve", "pen_state": "down"},
                               {**identity, "action": "lift", "pen_state": "up", "position": stroke["end"]}])
            quality = quality_signature(local)
            gap = left-last_right if last_right else None
            glyph_rows.append({
                "character": char, "unicode": glyph_code(char), "glyph_index": index, "line": line,
                "column": col, "origin": offset.tolist(), "shape_source": selected, "strokes": strokes,
                "variant_scale": amount, "outside_cell_fraction": quality["outside"], "seam_gap": quality["seam_gap"],
                "new_issues": new_quality_issues(quality_signature(base), quality), "gap_from_previous": gap,
            })
            all_curves.extend(curves)
            last_right = left + width
            pen = max(pen+step, last_right+1) + 3 + spacing + jitter*2.1*np.clip(rng.normal(), -2, 2)
        widest = max(widest, last_right)
    return {
        "kind": "kana-letter-stroke-document", "schema_version": 1, "text": text,
        "writer_id": model["writer"], "writer_provenance": model["writer_provenance"],
        "source": model["source"], "model_sha256": model_hash, "method": method, "seed": seed,
        "variant": number, "strength": strength, "variation_source": model["variation"]["source"],
        "coordinate_system": {"origin": "top_left", "x": "right", "y": "down", "units": "writing_cell",
                              "size": [widest + MARGIN, max(lines)*LINE_HEIGHT + CELL + 2*MARGIN],
                              "cell": CELL, "line_advance": LINE_HEIGHT},
        "glyphs": glyph_rows, "pen_events": events,
    }, all_curves


def export_letter(model_path, glyphs, text, output, *, seed, variants, strength, columns, ink, method):
    from .render import export_document
    if seed < 0 or not 1 <= variants <= 16 or not 0 <= strength <= 2 or not 1 <= columns <= 60 or len(text) > 1024:
        raise ValueError("Use 1–16 variants, 1–60 columns, strength 0–2 and up to 1024 characters")
    model = read_model(model_path)
    model_hash = digest(model_path)
    rows = []
    for number in range(variants):
        document, curves = compose(text, glyphs, model, model_hash, seed, number, strength, columns, method)
        files = export_document(output, f"variant-{number:02d}", document, curves, ink)
        rows.append({"variant": number, "files": files, "glyphs": len(document["glyphs"]),
                     "active_variants": sum(g["variant_scale"] > 0 for g in document["glyphs"]),
                     "structural_flags": sum(sum(g["new_issues"].values()) for g in document["glyphs"]),
                     "seam_gaps": sum(g["seam_gap"] > 1e-6 for g in document["glyphs"]),
                     "outside_cells": sum(g["outside_cell_fraction"] > 0 for g in document["glyphs"]),
                     "minimum_horizontal_gap": min((g["gap_from_previous"] for g in document["glyphs"]
                                                    if g["gap_from_previous"] is not None), default=None)})
    result = {"writer": model["writer"], "text": text, "strength": strength, "seed": seed,
              "ink": ink, "model_sha256": model_hash, "variants": rows}
    write_json(output / "index.json", result)
    return result
