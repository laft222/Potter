"""Build a letter checkpoint from outline fits and the preserved learning models."""
import logging
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image

from ..data import Reference, digest, read_json, write_json
from ..model import generate as individual_generate
from ..phase12.benchmark import choose_support, flatten_support, group_for, legacy_model
from ..phase12.data import (
    font_profiles,
    kana_glyphs,
    settings_from,
    usable,
    verify_source,
)
from ..phase12.estimation import estimates
from ..phase12.features import FeatureStore
from ..phase12.model import adapt_writer, curves_from_labels, style_labels
from ..phase12.outputs import load_population
from ..stroke_evaluate import export_csv
from ..stroke_metrics import compare_curves, mean_metrics
from ..stroke_synthetic import PENS, render_ink, synthetic_writer
from .selection import choose

LOG = logging.getLogger(__name__)
FOCUS = "すずトドあのぬみカキリ"
LEGACY_OUTPUTS = {"phase1", "phase1.1", "phase1.2", "ballpoint", "smoke"}


@dataclass(frozen=True)
class Settings:
    previous: object
    output: Path
    fonts: dict
    writers: tuple
    default: str
    support_count: int
    seed: int


def safe_output(path):
    path = path.resolve()
    if any(a.name in LEGACY_OUTPUTS and a.parent.name == "runs" for a in (path, *path.parents)):
        raise ValueError("Phase 1.3 needs a separate output path")
    return path


def read_settings(path, results=None):
    path = path.resolve()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    settings = raw["letters"]
    previous = settings_from(path.parent / settings["previous"])
    fonts = {font["id"]: font for font in (*previous.writers, *raw.get("fonts", []))}
    writers = tuple(settings["compare_writers"])
    if set(writers) - fonts.keys() or settings["default_writer"] not in writers:
        raise ValueError("Unknown candidate or letter font")
    if not 4 <= settings["support_count"] <= 80 or settings["seed"] < 0:
        raise ValueError("Use 4–80 support glyphs and a nonnegative seed")
    return Settings(previous, safe_output(results or path.parent / settings["output"]), fonts,
                    writers, settings["default_writer"], settings["support_count"], settings["seed"])


def font_data(settings, writer, glyphs):
    old = settings.previous.output / "teachers" / f"{writer}.json"
    font = settings.fonts[writer]
    font_path = verify_source(settings.previous, font)
    with TTFont(font_path, lazy=True) as f:
        kanji = sum(0x3400 <= cp < 0xa000 or 0x20000 <= cp <= 0x3134a for cp in f.getBestCmap())
    if old.is_file():
        teacher = read_json(old)
        if font.get("sha256") == teacher["source"]["sha256"]:
            return teacher, settings.previous.output / "outlines" / writer, kanji
    folder = settings.output / "outlines" / writer
    source, records, skipped = font_profiles(settings.previous, font, glyphs, images=folder)
    teacher = {"source": source, "records": records, "skipped": skipped}
    write_json(settings.output / "teachers" / f"{writer}.json", teacher)
    return teacher, folder, kanji


def mask_for(folder, prior):
    if prior is None:
        return None
    with Image.open(folder / f"{prior['sample_id']}.png") as image:
        return np.asarray(image.convert("L")) < 128


def curves_of(glyph, population, features, embedding, model):
    individual = individual_generate(glyph, model, "hybrid").curves(glyph)
    shared = curves_from_labels(glyph, style_labels(population, features(glyph.character),
                                                   population["selected"], embedding))
    return individual, shared


def comparison(curves, reference):
    values = compare_curves(curves, reference)[0]
    return {key: values[key] for key in ("stroke_chamfer", "frechet", "start_error", "end_error",
                                        "new_crossings", "missing_crossings",
                                        "new_connections", "missing_connections")}


def font_model(settings, writer, population, source, glyphs, features):
    data, outlines, kanji = font_data(settings, writer, glyphs)
    available = {sample["character"]: sample for sample in data["records"]}
    training = population["character_partitions"]["train"]
    picked = choose_support(usable(data["records"], settings.previous.minimum_confidence),
                            writer, training, settings.seed)
    support = flatten_support(picked, settings.support_count)
    if len(support) < settings.support_count:
        raise ValueError(f"{writer} has only {len(support)} confident support glyphs")
    personal = legacy_model(support, glyphs, source, settings.seed)
    method = population["selected"]
    embedding = adapt_writer(population, support, features, method)
    rows, characters = [], {}
    for char, glyph in glyphs.items():
        prior = available.get(char)
        mask = mask_for(outlines, prior)
        source_method, detail, all_curves, scores = choose(
            glyph, prior, *curves_of(glyph, population, features, embedding, personal), mask)
        group = next(key for key, groups in population["character_partitions"].items() if group_for(char) in groups)
        char_sample = {"method": source_method, "hybrid_method": detail, "partition": group,
                       "confidence": prior["confidence"] if prior else None,
                       "metrics": scores, "curves": {name: [c.tolist() for c in curves]
                                                     for name, curves in all_curves.items() if name != "chosen"}}
        characters[char] = char_sample
        if prior is None:
            continue
        target = [np.asarray(c) for c in prior["curves"]]
        rows.extend({"writer": writer, "character": char, "partition": group, "method": name,
                     "chosen": source_method, "hybrid_method": detail, "direct_confidence": prior["confidence"],
                     **scores[name], **comparison(curves, target)} for name, curves in all_curves.items())
    representation = {
        "schema_version": 1, "kind": "kana-letter-model", "writer": writer,
        "writer_provenance": data["source"], "source": source,
        "population_sha256": digest(settings.previous.output / "population.json"),
        "phase12_method": method, "training_kanji": 0, "kanji_cmap_count": kanji,
        "seed": settings.seed, "support_characters": [row["character"] for row in support],
        "variation": population["variation"], "characters": characters,
    }
    write_json(settings.output / "models" / f"{writer}.json", representation)
    LOG.info("%s: %d kana with outlines; chosen methods %s", writer, len(available),
             dict(Counter(row["method"] for row in characters.values())))
    return representation, rows, outlines


def synthetic(settings, glyphs, population, representation, features):
    results = []
    support = representation["support_characters"]
    rows = read_json(settings.output / "teachers" / f"{representation['writer']}.json")["records"]
    support = [r for r in rows if r["character"] in support]
    model = legacy_model(support, glyphs, population["source"], settings.seed)
    embedding = adapt_writer(population, support, features, population["selected"])
    for char in FOCUS:
        glyph = glyphs[char]
        truth = synthetic_writer(glyph).curves(glyph)
        for pen, spec in PENS.items():
            if pen not in {"thin_round", "angled_ellipse", "offset_ellipse"}:
                continue
            mask = render_ink(truth, spec, settings.previous.base.resolution)
            prior = estimates(glyph, mask, settings.previous.base.fit_iterations)
            shape = curves_of(glyph, population, features, embedding, model)
            _, _, candidates, _ = choose(glyph, prior, *shape, mask)
            results.extend({"character": char, "pen": pen, "method": name, **comparison(curves, truth)}
                           for name, curves in candidates.items() if name in {"direct", "hybrid", "chosen"})
    return results


def build(settings):
    from .visuals import comparisons, font_samples

    population = load_population(settings.previous.output / "population.json")
    with Reference(settings.previous.base.reference) as reference:
        glyphs = kana_glyphs(reference)
        source = reference.source
    if population["source"] != source:
        raise ValueError("KanjiVG does not match the Phase 1.2 model")
    features = FeatureStore(glyphs)
    rows = []
    fonts = {}
    by_method = []
    models = []
    for writer in settings.writers:
        model, measurements, outlines = font_model(settings, writer, population, source, glyphs, features)
        models.append(model)
        comparisons(settings.output / "comparisons" / f"{writer}.png", model, outlines, FOCUS)
        rows.extend(measurements)
        counts = Counter(v["method"] for v in model["characters"].values())
        fonts[writer] = {"provenance": model["writer_provenance"], "kana_supported": len(model["characters"]),
                         "kana_in_font": sum(r["confidence"] is not None for r in model["characters"].values()),
                         "kanji_in_font": model["kanji_cmap_count"], "methods_chosen": dict(counts)}
        for method in sorted({r["method"] for r in measurements}):
            for part in ("all", "test"):
                selected = [r for r in measurements if r["method"] == method
                            and (part == "all" or r["partition"] == part)]
                numbers = [{k: v for k, v in r.items() if isinstance(v, (int, float))} for r in selected]
                by_method.append({"writer": writer, "partition": part, "method": method,
                                  "count": len(selected), **mean_metrics(numbers)})
    font_samples(settings.output / "comparisons" / "font-choices.png", models, glyphs, settings.seed)
    default = next(model for model in models if model["writer"] == settings.default)
    if not (settings.output / "teachers" / f"{settings.default}.json").exists():
        teacher, _, _ = font_data(settings, settings.default, glyphs)
        write_json(settings.output / "teachers" / f"{settings.default}.json", teacher)
    synthetic_rows = synthetic(settings, glyphs, population, default, features)
    export_csv(settings.output / "benchmark" / "characters.csv", rows)
    export_csv(settings.output / "benchmark" / "methods.csv", by_method)
    export_csv(settings.output / "benchmark" / "synthetic.csv", synthetic_rows)
    write_json(settings.output / "benchmark" / "report.json", {
        "default_writer": settings.default, "fonts": fonts, "methods": by_method,
        "outline_centerline_observed": False, "reader_study_performed": False,
        "reference_for_curves": "phase12_estimates_from_same_outlines", "synthetic": {
            name: mean_metrics([{k: v for k, v in row.items() if isinstance(v, (int, float))}
                               for row in synthetic_rows if row["method"] == name])
            for name in ("direct", "hybrid", "chosen")},
    })
