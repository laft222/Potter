"""Group-held-out character and writer experiments for the Phase 1.2 model."""

import logging
import random
from collections import defaultdict
from itertools import combinations

import numpy as np

from ..data import Reference, digest, kana_family, read_json, write_json
from ..model import fit_model
from ..model import generate as legacy_generate
from ..stroke_data import GeometryFit
from ..stroke_evaluate import export_csv
from ..stroke_metrics import compare_curves, mean_metrics
from ..stroke_synthetic import PENS, render_ink, synthetic_writer
from .curves import KNOTS, LOCAL_SIZE, new_quality_issues, quality_signature
from .data import kana_glyphs, usable
from .estimation import estimates
from .features import FeatureStore
from .model import (
    METHODS,
    adapt_writer,
    curves_from_labels,
    style_labels,
    train_population,
    variant,
    variation_distribution,
)

LOG = logging.getLogger(__name__)
PRIMARY = "stroke_chamfer"
FOCUS = "すずトドミ"
LEGACY_METHODS = {"phase11_statistics": "structure", "phase11_rbf": "hybrid"}


def group_for(character):
    c = kana_family(character)
    code = ord(c)
    if 0x30a1 <= code <= 0x30f6 or code in {0x30fd, 0x30fe}:
        return kana_family(chr(code-0x60))
    return c


def partitions(samples, seed):
    groups = sorted({group_for(s["character"]) for s in samples})
    rng = random.Random(seed)
    rng.shuffle(groups)
    focus = sorted({group_for(c) for c in FOCUS} & set(groups))
    rest = [g for g in groups if g not in focus]
    test_count = max(5, round(.25 * len(groups)))
    test = [*focus, *rest[:max(0, test_count-len(focus))]]
    rest = [g for g in rest if g not in test]
    dev_count = max(3, round(.18*len(groups)))
    return {"train": sorted(rest[dev_count:]), "development": sorted(rest[:dev_count]), "test": sorted(test)}


def select_samples(samples, writers, families):
    return [s for s in samples if s["writer"] in writers and group_for(s["character"]) in families]


def choose_support(samples, writer, families, seed):
    matches = select_samples(samples, {writer}, families)
    by_char = defaultdict(list)
    for sample in matches:
        by_char[sample["character"]].append(sample)
    groups = defaultdict(list)
    for character in sorted(by_char):
        groups[group_for(character)].append(character)
    # Spread small support sets over distinct groups and both scripts.
    by_group = sorted(groups)
    rng = random.Random(f"{seed}:{writer}")
    rng.shuffle(by_group)
    for values in groups.values():
        rng.shuffle(values)
    chosen = []
    while by_group:
        for group in by_group:
            chosen.append(groups[group].pop())
        by_group = [g for g in by_group if groups[g]]
    return [by_char[c] for c in chosen]


def flatten_support(support, budget):
    return [sample for batch in support[:budget] for sample in batch]


def legacy_model(support, glyphs, source, seed):
    examples = {}
    for sample in support:
        geometry = sample.get("stage11_geometry")
        if not geometry:
            continue
        char = sample["character"]
        examples[char] = (glyphs[char], GeometryFit(np.asarray(geometry["global"]),
                                                  np.asarray(geometry["local"]),
                                                  max(.15, geometry["confidence"])))
    if len(examples) < 4:
        return None
    manifest = {"train": list(examples), "writer": {"writer_id": support[0]["writer"]},
                "reference": source, "split_id": "matched-phase12-support",
                "settings": {"seed": seed}}
    return fit_model(examples, manifest, learn_width=False)


def row_score(character, method, curves, sample, stage, *, budget, writer, cohort, extra=None):
    target = [np.asarray(c) for c in sample["curves"]]
    overall, strokes, _ = compare_curves(curves, target)
    return {
        "character": character, "method": method, "stage": stage, "budget": budget,
        "writer": writer, "cohort": cohort, "sample_id": sample["sample_id"],
        "target_kind": sample["kind"], "confidence": sample["confidence"],
        **overall, "strokes": strokes, **(extra or {}),
    }


def evaluate_budget(model, features, glyphs, writer, support, queries, budget, cohort,
                    source, seed, methods, stage="unseen_characters", extras=False, baseline=True):
    old = None
    if baseline:
        old = legacy_model(support, glyphs, source, seed)
        methods = ("reference", *(LEGACY_METHODS if old else ()), *methods)
    embeddings = {m: adapt_writer(model, support, features, m) for m in methods if m in METHODS}
    rows = []
    for sample in queries:
        char = sample["character"]
        glyph = glyphs[char]
        block = features(char)
        for method in methods:
            if method == "reference":
                curves = [stroke.cubics for stroke in glyph.strokes]
            elif method in LEGACY_METHODS:
                curves = legacy_generate(glyph, old, LEGACY_METHODS[method], seed).curves(glyph)
            else:
                values = style_labels(model, block, method, embeddings[method])
                curves = curves_from_labels(glyph, values)
            rows.append(row_score(char, method, curves, sample, stage,
                                  budget=budget, writer=writer, cohort=cohort))
            if extras and method in METHODS:
                local = values[:, 6:].reshape(-1, len(KNOTS), 2)
                no_cubic = local[:, :1] * (1-KNOTS[None, :, None]) + local[:, -1:] * KNOTS[None, :, None]
                simplified = np.column_stack((values[:, :6], no_cubic.reshape(len(values), LOCAL_SIZE)))
                rows.append(row_score(char, f"{method}_linear_field", curves_from_labels(glyph, simplified),
                                      sample, stage, budget=budget, writer=writer, cohort=cohort))
    return rows


def summarize(rows):
    keys = ("arc_mean_distance", PRIMARY, "glyph_chamfer", "frechet", "start_error", "end_error",
            "length_error", "relative_length_error", "heading_error_deg", "tangent_error_deg", "curvature_mae",
            "normalized_shape_distance", "relative_position_error", "new_crossings", "missing_crossings",
            "new_connections", "missing_connections", "sharp_turns", "seam_gap_max", "cell_outside_fraction",
            "degenerate_stroke")
    table = defaultdict(list)
    for row in rows:
        table[(row["cohort"], row["stage"], row["writer"], row["budget"], row["method"])].append(row)
    summaries = []
    for (cohort, stage, writer, budget, method), samples in sorted(table.items()):
        results = mean_metrics([{k: r[k] for k in keys} for r in samples])
        summaries.append({"cohort": cohort, "stage": stage, "writer": writer,
                          "budget": budget, "method": method, "count": len(samples), **results})
    aggregates = defaultdict(list)
    for row in summaries:
        aggregates[(row["cohort"], row["stage"], row["budget"], row["method"])].append(row)
    for (cohort, stage, budget, method), samples in sorted(aggregates.items()):
        aggregate = mean_metrics([{k: row[k] for k in keys} for row in samples])
        summaries.append({"cohort": cohort, "stage": stage, "writer": "all_mean_per_writer",
                          "budget": budget, "method": method, "count": sum(s["count"] for s in samples), **aggregate})
    return summaries


def estimate_quality(settings, glyphs):
    focus = "あきさすずぬのソトドメミ"
    items = []
    for char in focus:
        glyph = glyphs[char]
        truth = synthetic_writer(glyph).curves(glyph)
        for pen in ("thin_round", "angled_ellipse", "offset_ellipse"):
            mask = render_ink(truth, PENS[pen], settings.base.resolution)
            record = estimates(glyph, mask, settings.base.fit_iterations)
            previous = record["stage11_geometry"]
            curves = GeometryFit(np.asarray(previous["global"]), np.asarray(previous["local"]), 1.).curves(glyph)
            old, _, _ = compare_curves(curves, truth)
            updated, _, _ = compare_curves([np.asarray(c) for c in record["curves"]], truth)
            items.append({"character": char, "pen": pen, "selected": record["method"],
                          "old": old, "new": updated, "confidence": record["confidence"]})
    return {
        "kind": "synthetic_known_trajectory", "cases": items,
        "by_pen": {pen: {method: mean_metrics([r[method] for r in items if r["pen"] == pen])
                         for method in ("old", "new")}
                   for pen in ("thin_round", "angled_ellipse", "offset_ellipse")},
    }


def measured_repeat_distances(samples):
    groups = defaultdict(list)
    for record in samples:
        if record["kind"] == "observed_pen":
            curves = [np.asarray(c) for c in record["curves"]]
            groups[record["writer"], record["character"]].append(curves)
    rows = []
    for (writer, character), items in groups.items():
        if len(items) >= 2:
            comparisons = [compare_curves(a, b)[0] for a, b in combinations(items, 2)]
            rows.append({"writer": writer, "character": character, "count": len(items),
                         "mean": mean_metrics(comparisons)})
    return rows


def evaluate_variation(glyphs, features, model, method, distribution, support, queries, seed):
    embedding = adapt_writer(model, support, features, method)
    results = []
    for sample in queries:
        char = sample["character"]
        glyph = glyphs[char]
        values = style_labels(model, features(char), method, embedding)
        canonical = curves_from_labels(glyph, values)
        signature = quality_signature(canonical)
        reference = [s.cubics for s in glyph.strokes]
        target = [np.asarray(x) for x in sample["curves"]]
        reference_signature = quality_signature(reference)
        target_distance = compare_curves(canonical, target)[0][PRIMARY]
        for index in (1, 2, 3):
            trial = {}
            for guarded in (False, True):
                name = "guarded" if guarded else "unguarded"
                curves, factor = variant(glyph, values, distribution, seed, index, guard=guarded)
                repeated, _ = variant(glyph, values, distribution, seed, index, guard=guarded)
                profile = quality_signature(curves)
                trial[name] = {
                    "factor": factor,
                    "delta": compare_curves(curves, canonical)[0]["arc_mean_distance"],
                    "target_chamfer": compare_curves(curves, target)[0][PRIMARY],
                    "same_seed_exact": all(np.array_equal(c, r) for c, r in zip(curves, repeated)),
                    **new_quality_issues(signature, profile),
                }
            results.append({"writer": sample["writer"], "character": char, "variant": index,
                            "canonical_chamfer": target_distance,
                            "canonical_vs_reference": new_quality_issues(reference_signature, signature), **trial})
    return results


def quality_report(dataset, queries, settings):
    by_writer = {}
    characters = {s["character"] for s in queries}
    for writer in dataset["sources"]:
        records = [s for s in dataset["samples"] if s["writer"] == writer and s["kind"] == "font_estimated"]
        selected = [s for s in records if s["character"] in characters]
        focus = [s for s in records if s["character"] in FOCUS]
        by_writer[writer] = {
            "sample_count": len(records), "quality_accepted": sum(s["confidence"] >= settings.minimum_confidence for s in records),
            "selected_spline": sum(s["method"] == "ordered-spline" for s in records),
            "test_family_diagnostics": {k: mean_metrics([s[k] for s in selected if k in s])
                                        for k in ("diagnostic", "stage11")},
            "focus": [{
                "character": s["character"], "method": s["method"], "confidence": s["confidence"],
                "starts": s["starts"], "diagnostic": s["diagnostic"], "stage11": s["stage11"],
            } for s in focus],
        }
    return by_writer


def write_scores(output, rows, summaries):
    export_csv(output / "characters.csv", [{k: v for k, v in row.items() if k != "strokes"} for row in rows])
    export_csv(output / "strokes.csv", [
        {**{k: row[k] for k in ("writer", "character", "sample_id", "method", "cohort", "stage", "budget", "confidence")},
         "stroke_order": i, **stroke}
        for row in rows for i, stroke in enumerate(row["strokes"], 1)
    ])
    export_csv(output / "models.csv", summaries)


def benchmark(settings):
    data_path = settings.output / "dataset.json"
    dataset = read_json(data_path)
    with Reference(settings.base.reference) as ref:
        glyphs = kana_glyphs(ref)
        if dataset["reference"] != ref.source:
            raise ValueError("Prepared dataset uses a different KanjiVG revision")
        source = ref.source
    features = FeatureStore(glyphs)
    samples = dataset["samples"]
    accepted = usable(samples, settings.minimum_confidence)
    folds = partitions(samples, settings.seed)
    development = [w for w in settings.evaluation_writers if w not in settings.final_writers]
    final = list(settings.final_writers)
    support_by_writer = {w: choose_support(accepted, w, folds["train"], settings.seed) for w in settings.evaluation_writers}
    output = settings.output / "benchmark"
    rows, partitions_log = [], {}
    for writer in development:
        training = select_samples(accepted, set(development)-{writer}, folds["train"])
        model = train_population(training, features, settings.seed)
        support = flatten_support(support_by_writer[writer], settings.deployment_budget)
        queries = select_samples(samples, {writer}, folds["development"])
        rows.extend(evaluate_budget(model, features, glyphs, writer, support, queries, settings.deployment_budget,
                                   "development", source, settings.seed, METHODS))
        partitions_log[writer] = {"population_writers": model["training_writers"],
                                  "support": sorted({r["character"] for r in support}),
                                  "queries": sorted({r["character"] for r in queries})}
        LOG.info("Development fold %s used %d unseen glyphs", writer, len(queries))
    selection_rows = [s for s in summarize(rows) if s["writer"] == "all_mean_per_writer" and s["method"] in METHODS]
    selected = min(selection_rows, key=lambda row: row[PRIMARY])["method"]
    LOG.info("Selected %s solely on development writers and glyph groups", selected)
    common = select_samples(accepted, set(development), folds["train"])
    population = train_population(common, features, settings.seed)
    population["selected"] = selected
    population["source"] = source
    population["character_partitions"] = folds
    population["dataset_sha256"] = digest(data_path)
    population["development"] = selection_rows
    population["variation"] = variation_distribution(population, common, features, selected)
    population_path = settings.output / "population.json"
    write_json(population_path, population)

    variant_rows, profiles, final_queries = [], {}, []
    for writer in final:
        queries = select_samples(samples, {writer}, folds["test"])
        final_queries.extend(queries)
        batches = support_by_writer[writer]
        for budget in settings.budgets:
            support = flatten_support(batches, budget)
            if len(batches) < budget:
                raise ValueError(f"Insufficient usable support for {writer} and budget {budget}")
            rows.extend(evaluate_budget(population, features, glyphs, writer, support, queries, budget,
                                       "unseen_writer", source, settings.seed, METHODS,
                                       extras=budget == settings.deployment_budget))
        support = flatten_support(batches, settings.deployment_budget)
        rows.extend(evaluate_budget(population, features, glyphs, writer, support, support, settings.deployment_budget,
                                   "unseen_writer", source, settings.seed, (selected,),
                                   stage="support_reconstruction", baseline=False))
        profile = {
            "schema_version": 1, "kind": "plotter-kana-writer", "writer": writer, "method": selected,
            "population_sha256": digest(population_path), "provenance": dataset["sources"][writer],
            "support_characters": [batch[0]["character"] for batch in batches[:settings.deployment_budget]],
            "embedding": adapt_writer(population, support, features, selected).tolist(),
        }
        profiles[writer] = profile
        write_json(settings.output / "profiles" / f"{writer}.json", profile)
        variant_rows.extend(evaluate_variation(glyphs, features, population, selected, population["variation"],
                                              support, queries, settings.seed))
        partitions_log[writer] = {
            "population_writers": population["training_writers"], "support": profile["support_characters"],
            "queries": sorted({r["character"] for r in queries}),
        }
        LOG.info("Final writer %s evaluated on %d held-out glyphs", writer, len(queries))
    for writer in development:
        support = flatten_support(support_by_writer[writer], settings.deployment_budget)
        queries = select_samples(samples, {writer}, folds["test"])
        rows.extend(evaluate_budget(population, features, glyphs, writer, support, queries, settings.deployment_budget,
                                   "known_writer", source, settings.seed, METHODS, extras=True))
    summaries = summarize(rows)
    write_scores(output, rows, summaries)
    estimates_report = quality_report(dataset, final_queries, settings)
    synthetic = estimate_quality(settings, glyphs)
    variation_summary = {}
    for name in ("unguarded", "guarded"):
        accepted_rows = [r[name] for r in variant_rows]
        variation_summary[name] = {
            **mean_metrics([{k: v for k, v in v.items() if k != "same_seed_exact"} for v in accepted_rows]),
            "nonzero_count": sum(v["delta"] > 1e-6 for v in accepted_rows),
            "all_reproducible": all(v["same_seed_exact"] for v in accepted_rows),
            "problematic_count": sum(any(v[k] for k in ("changed_crossings", "lost_connections",
                                     "changed_self_crossings", "added_sharp_turns", "added_reversals"))
                                     for v in accepted_rows),
        }
    write_json(output / "report.json", {
        "schema_version": 1, "kind": "plotter-kana-benchmark", "seed": settings.seed,
        "reference": source, "sources": dataset["sources"], "selected_method": selected,
        "selected_without_final_writers": True, "budget": list(settings.budgets),
        "character_groups": folds, "writer_splits": partitions_log, "summary": summaries,
        "summary_by_target_kind": {
            kind: summarize([row for row in rows if row["target_kind"] == kind])
            for kind in sorted({row["target_kind"] for row in rows})
        },
        "font_estimation": estimates_report, "synthetic_estimation": synthetic,
        "variation": {"source": population["variation"]["source"], "count": len(variant_rows),
                      "summary": variation_summary, "cases": variant_rows,
                      "heldout_observed_repeat_groups": measured_repeat_distances(final_queries)},
        "minimum_confidence_for_training": settings.minimum_confidence,
        "missing_targets": dataset["skipped"],
        "actual_pen_trajectory_observed": any(s["kind"] == "observed_pen" for s in samples),
    })
    write_json(output / "focus.json", [
        {k: value for k, value in r.items() if k != "target_kind"} for r in rows
        if r["character"] in FOCUS and r["stage"] == "unseen_characters" and r["budget"] == settings.deployment_budget
        and r["cohort"] != "development" and r["method"] in {"reference", "phase11_rbf", selected}
    ])
    return population, profiles
