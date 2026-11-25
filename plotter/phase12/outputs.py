"""Stroke SVG, JSON and PNG for kana glyphs and multi-line text."""

import json
import unicodedata
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

from ..data import (
    KANA,
    Reference,
    atomic_bytes,
    digest,
    glyph_code,
    read_json,
    write_json,
)
from ..export import path_data, svg_root, write_png, xml
from ..geometry import CELL, evaluate, sample_times
from ..stroke_visuals import BACKGROUND, INK, stroke_tile, typography
from .curves import LABEL_SIZE, new_quality_issues, quality_signature
from .data import font_profiles, kana_glyphs, observed_samples, usable
from .features import FEATURE_VERSION, FeatureStore
from .model import (
    adapt_writer,
    curves_from_labels,
    style_labels,
    variant,
    variation_distribution,
)


def load_population(path):
    model = read_json(path)
    if (model.get("kind") != "plotter-kana-population" or model.get("schema_version") != 1
            or model.get("feature_version") != FEATURE_VERSION
            or model["selected"] not in model["models"]):
        raise ValueError("Invalid or unsupported kana population checkpoint")
    if not model["training_writers"] or not model["training_characters"]:
        raise ValueError("The population checkpoint has no training metadata")
    return model


def validate_profile(profile, population_path, model, features):
    if (profile.get("kind") != "plotter-kana-writer" or profile.get("schema_version") != 1
            or profile["population_sha256"] != digest(population_path)
            or profile["method"] not in model["models"]):
        raise ValueError("The writer embedding does not belong to this population")
    embedding = np.asarray(profile["embedding"], dtype=float)
    dimension = features(model["training_characters"][0])["adapt"].shape[1]
    if embedding.shape != (dimension, LABEL_SIZE) or not np.isfinite(embedding).all():
        raise ValueError("Invalid writer embedding")
    return embedding


def kana_text(text):
    value = unicodedata.normalize("NFC", text).replace("\r\n", "\n")
    invalid = set(value)-set(KANA)-{" ", "　", "\n"}
    if invalid:
        offending = "".join(sorted(invalid))
        raise ValueError(f"Phase 1.2 accepts kana, spaces and newlines only. Unsupported: {offending}")
    if not any(c in KANA for c in value):
        raise ValueError("Provide at least one kana character")
    return value


def writer_profile(settings, population_path, output, *, font=None, characters=None,
                   writer_id=None, observed=None, method=None):
    model = load_population(population_path)
    if (font is None) == (observed is None):
        raise ValueError("Choose exactly one of --font and --samples")
    with Reference(settings.base.reference) as source:
        glyphs = kana_glyphs(source)
        if source.source != model["source"]:
            raise ValueError("KanjiVG reference differs from the population checkpoint")
    features = FeatureStore(glyphs)
    if observed is not None:
        provenance, records = observed_samples(observed, glyphs)
    else:
        if not writer_id or not characters:
            raise ValueError("Font adaptation requires --writer and --characters")
        wanted = tuple(dict.fromkeys(c for c in kana_text(characters) if c in KANA))
        if set(wanted) - set(glyphs):
            raise ValueError("Some support characters have no KanjiVG geometry")
        writer = {"id": writer_id, "font": str(font), "origin": "User-supplied font for local adaptation"}
        provenance, records, _ = font_profiles(settings, writer, wanted, allow_blank=False)
    writer = provenance["writer_id"]
    accepted = usable(records, settings.minimum_confidence)
    if not accepted:
        raise ValueError("No adaptation sample passed the geometry confidence threshold")
    method = method or model["selected"]
    if method not in model["models"]:
        raise ValueError("Method was not included in the population checkpoint")
    distribution = None
    if any(s["kind"] == "observed_pen" for s in accepted):
        learned = variation_distribution(model, accepted, features, method)
        if learned["source"] == "within_writer_glyph_observed_repeats":
            distribution = learned
    profile = {
        "schema_version": 1, "kind": "plotter-kana-writer", "writer": writer, "method": method,
        "population_sha256": digest(population_path), "provenance": provenance,
        "support_characters": sorted({s["character"] for s in accepted}),
        "excluded_samples": [s["sample_id"] for s in records if s not in accepted],
        "embedding": adapt_writer(model, accepted, features, method).tolist(),
    }
    if distribution is not None:
        profile["variation"] = distribution
    write_json(output, profile)
    return profile


def stroke_record(stroke, curve, index):
    return {
        "stroke_id": stroke.id, "stroke_order": index, "stroke_direction": "start_to_end",
        "curve_type": "piecewise_cubic_bezier", "curve_parameters": {"segments": curve.tolist()},
        "start": curve[0, 0].tolist(), "end": curve[-1, -1].tolist(),
        "component_path": list(stroke.component_path), "ink_radius_profile": None,
        "pressure": None, "velocity": None, "acceleration": None, "timestamp": None,
    }


def assemble_text(text, glyphs, features, model, profile, embedding, seed, number, strength, columns):
    distribution = profile.get("variation", model["variation"])
    geometry, glyph_rows, events = [], [], []
    line, column, visited = 0, 0, 0
    max_columns = 1
    method, writer = profile["method"], profile["writer"]
    advance, baseline, margin = 103., 120., 16.
    for character in text:
        if character == "\n":
            line += 1
            column = 0
            continue
        if column >= columns:
            line += 1
            column = 0
        if character in {" ", "　"}:
            column += 1
            continue
        glyph = glyphs.get(character)
        if glyph is None:
            raise ValueError(f"KanjiVG has no ordered strokes for {character} ({glyph_code(character)})")
        values = style_labels(model, features(character), method, embedding)
        curves, factor = variant(glyph, values, distribution, seed, number, strength=strength, occurrence=visited)
        canonical = curves_from_labels(glyph, values)
        quality = quality_signature(curves)
        max_columns = max(max_columns, column+1)
        offset = np.array([margin + column*advance, margin + line*baseline])
        transformed = [curve+offset for curve in curves]
        records = [stroke_record(stroke, curve, i) for i, (stroke, curve) in enumerate(zip(glyph.strokes, transformed), 1)]
        for record in records:
            sid = record["stroke_id"]
            event = {"glyph_index": visited, "stroke_id": sid}
            events.extend([
                {**event, "action": "move", "pen_state": "up", "position": record["start"]},
                {**event, "action": "lower", "pen_state": "down", "position": record["start"]},
                {**event, "action": "trace_curve", "pen_state": "down"},
                {**event, "action": "lift", "pen_state": "up", "position": record["end"]},
            ])
        glyph_rows.append({
            "character": character, "glyph_index": visited, "unicode": glyph_code(character),
            "line": line, "column": column, "origin": offset.tolist(), "components": glyph.components,
            "strokes": records, "variant_scale": factor,
            "quality": {"outside_cell_fraction": quality["outside"], "seam_gap": quality["seam_gap"],
                        "against_kanjivg": new_quality_issues(quality_signature([s.cubics for s in glyph.strokes]), quality),
                        "against_canonical": new_quality_issues(quality_signature(canonical), quality)},
        })
        geometry.extend(transformed)
        visited += 1
        column += 1
    width, height = max_columns*advance + 2*margin + (CELL-advance), line*baseline + CELL + 2*margin
    return {
        "schema_version": 1, "kind": "kana-stroke-document", "text": text,
        "writer_id": writer, "method": method, "source": model["source"],
        "writer_provenance": profile["provenance"], "population_sha256": profile["population_sha256"],
        "seed": seed, "variant": number, "variance_source": distribution["source"],
        "coordinate_system": {"units": "writing_cell", "origin": "top_left", "x": "right", "y": "down",
                              "size": [width, height], "cell": CELL, "advance": advance, "line_advance": baseline},
        "glyphs": glyph_rows, "pen_events": events,
    }, geometry


def document_svg(document, curves):
    width, height = document["coordinate_system"]["size"]
    root = svg_root(width, height)
    tag = xml("metadata")
    tag.text = json.dumps({key: document[key] for key in
                           ("source", "writer_id", "population_sha256", "seed", "variant")}, ensure_ascii=False)
    root.append(tag)
    i = 0
    for glyph in document["glyphs"]:
        group = xml("g", **{"data-glyph": glyph["character"], "data-index": str(glyph["glyph_index"])})
        for stroke in glyph["strokes"]:
            group.append(xml("path", d=path_data(curves[i]), fill="none", stroke="#172532",
                             **{"stroke-width": "1.35", "stroke-linecap": "round", "stroke-linejoin": "round",
                                "data-order": str(stroke["stroke_order"])}))
            i += 1
        root.append(group)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def document_png(document, curves):
    width, height = document["coordinate_system"]["size"]
    scale = 3
    if width * height * scale**2 > 36_000_000:
        raise ValueError("The rendered page is too large. Split the text across several exports")
    canvas = Image.new("RGB", (round(width*scale), round(height*scale)), "white")
    drawing = ImageDraw.Draw(canvas)
    for curve in curves:
        points = evaluate(curve, sample_times(curve, .45))*scale
        drawing.line([tuple(p) for p in points], fill="#172532", width=4, joint="curve")
    return canvas.resize((round(width*1.4), round(height*1.4)), Image.Resampling.LANCZOS)


def generate_text(settings, population_path, profile_path, text, output, *,
                  seed, variants, strength, columns):
    text = kana_text(text)
    if (not 1 <= variants <= 16 or not 1 <= columns <= 60 or not 0 <= strength <= 2
            or seed < 0 or len(text) > 1024):
        raise ValueError("Use 1–16 variants, 1–60 columns, 0–2 strength and up to 1024 text characters")
    model = load_population(population_path)
    profile = read_json(profile_path)
    with Reference(settings.base.reference) as reference:
        glyphs = kana_glyphs(reference)
        if model["source"] != reference.source:
            raise ValueError("KanjiVG reference differs from the population checkpoint")
    features = FeatureStore(glyphs)
    embedding = validate_profile(profile, population_path, model, features)
    variants_index = []
    for number in range(variants):
        document, curves = assemble_text(text, glyphs, features, model, profile, embedding, seed, number, strength, columns)
        stem = f"variant-{number:02d}"
        files = {kind: f"{stem}.{kind}" for kind in ("json", "svg", "png")}
        write_json(output / files["json"], document)
        atomic_bytes(output / files["svg"], document_svg(document, curves))
        write_png(output / files["png"], document_png(document, curves),
                  {"reference": model["source"], "writer": profile["writer"], "seed": seed, "variant": number})
        variants_index.append({
            "variant": number, "files": files, "characters": len(document["glyphs"]),
            "out_of_cell_glyphs": sum(row["quality"]["outside_cell_fraction"] > 0 for row in document["glyphs"]),
            "broken_seams": sum(row["quality"]["seam_gap"] > 1e-6 for row in document["glyphs"]),
            "active_variations": sum(row["variant_scale"] > 0 for row in document["glyphs"]),
            "new_issues_vs_canonical": sum(sum(row["quality"]["against_canonical"].values())
                                            for row in document["glyphs"]),
        })
    write_json(output / "index.json", {"schema_version": 1, "text": text, "writer": profile["writer"],
                                      "seed": seed, "references": model["source"], "variants": variants_index})
    return variants_index


def model_sheet(settings, population_path, profile_path, output, characters="すずトドミあぬ"):
    model, profile = load_population(population_path), read_json(profile_path)
    writer = profile["writer"]
    teacher = read_json(settings.output / "teachers" / f"{writer}.json")
    samples = {r["character"]: r for r in teacher["records"]}
    with Reference(settings.base.reference) as reference:
        if model["source"] != reference.source:
            raise ValueError("KanjiVG reference differs from the population checkpoint")
        glyphs = kana_glyphs(reference)
    features = FeatureStore(glyphs)
    embedding = validate_profile(profile, population_path, model, features)
    characters = [c for c in kana_text(characters) if c in samples]
    report = read_json(settings.output / "benchmark" / "report.json")
    observed = teacher["source"]["kind"] == "observed_pen"
    labels = (("実測線", "基準線", "比較用実測線") if observed else ("元の字形", "基準線", "推定線"))
    labels += ("生成線", "変種 1", "変種 2", "変種 3")
    width, left, cell, row_height = 968, 102, 110, 127
    image = Image.new("RGB", (width, 86+row_height*len(characters)+44), BACKGROUND)
    drawer = ImageDraw.Draw(image)
    title = teacher["source"].get("name", writer)
    drawer.text((19, 9), f"仮名の中心軌跡  {title}", font=typography(24, True), fill=INK)
    source_note = "取り込んだ筆順付き XY 軌跡を表示" if observed else "元フォントから別工程で軌跡を推定"
    drawer.text((20, 47), f"{profile['method']} ／ {source_note}", font=typography(13), fill=INK)
    for i, label in enumerate(labels):
        drawer.text((left+121*i, 69), label, font=typography(13, True), fill=INK)
    meta = {"reference": model["source"], "writer": teacher["source"], "method": profile["method"]}
    for i, char in enumerate(characters):
        y = 91+i*row_height
        glyph = glyphs[char]
        values = style_labels(model, features(char), profile["method"], embedding)
        record = samples[char]
        drawer.text((20, y+22), char, font=typography(28, True), fill=INK)
        subset = "評価群" if char in report["writer_splits"][writer]["queries"] else "参考"
        drawer.text((20, y+62), subset, font=typography(12), fill=INK)
        mask_path = settings.output / "outlines" / writer / f"{record['sample_id']}.png"
        if mask_path.exists():
            with Image.open(mask_path) as outline:
                image.paste(outline.convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS), (left, y))
        else:
            image.paste(stroke_tile([np.asarray(c) for c in record["curves"]], cell), (left, y))
        for j, curves in enumerate(([s.cubics for s in glyph.strokes], [np.asarray(c) for c in record["curves"]],
                                    *[variant(glyph, values, model["variation"], settings.seed, n)[0] for n in range(4)]), 1):
            image.paste(stroke_tile(curves, cell), (left+j*121, y))
    drawer.text((20, 91+row_height*len(characters)), "中心線は同じ線幅で表示。", font=typography(12), fill=INK)
    write_png(output, image, meta)
