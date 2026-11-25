"""Stage C replay of saved models against independently estimated centerlines."""

import csv
import logging
from io import StringIO
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

from .data import Reference, atomic_bytes, digest, glyph_code, read_json, write_json
from .evaluation import paired_interval
from .export import trajectory
from .fitting import Fit
from .model import Prediction, available_methods, generate, validate_model
from .pipeline import check_manifest
from .stroke_data import HIGH_CONFIDENCE, read_bundle, read_target_curves
from .stroke_metrics import (
    DEFAULT_SAMPLES,
    average,
    compare_curves,
    mean_metrics,
    sample_curve,
)

LOG = logging.getLogger(__name__)
PRIMARY = "stroke_chamfer"
NOTES = {
    "target": "Font-derived estimated centerlines. No observed writing trajectory for either writer.",
    "units": "KanjiVG 109-unit writing cell; heading and tangent errors are in degrees",
    "sampling": "Each stroke is sampled uniformly by arc-length fraction, including endpoints",
    "primary": "Symmetric Chamfer averaged over corresponding strokes; smaller is closer",
    "arc_mean_distance": "Mean distance at matched arc-length fractions, then average across strokes",
    "glyph_chamfer": "Symmetric nearest-point distance across the union of all stroke samples",
    "frechet": "Ordered discrete Fréchet, averaged across corresponding strokes",
    "normalized_shape_distance": "Remove glyph translation and isotropic scale for the secondary shape score",
    "structure": "Interior transverse crossings and endpoint contacts within 3 units, compared with estimated curves",
    "confidence": "Uncalibrated heuristic for the estimated target, without observed true trajectories",
    "split": "Phase 1 comparison split, already examined historically. Held-out examples are not a fresh final test.",
    "outline": "Historical IoU is read from Phase 1 output only for the identical saved model",
    "variations": "Model draws from across-glyph residuals; no writer repeat-sample distribution is observed",
}


def compare_method(glyph, curves, target, samples, baseline=None):
    scores, strokes, pairs = compare_curves(curves, target, samples)
    if baseline is not None:
        scores["improvement_over_reference"] = baseline["score"][PRIMARY] - scores[PRIMARY]
        for stroke, original in zip(strokes, baseline["strokes"]):
            stroke["improvement_over_reference"] = original[PRIMARY] - stroke[PRIMARY]
    else:
        scores["improvement_over_reference"] = 0.
        for stroke in strokes:
            stroke["improvement_over_reference"] = 0.
    for i, (stroke, metrics) in enumerate(zip(glyph.strokes, strokes), 1):
        metrics["stroke_id"] = stroke.id
        metrics["order"] = i
        metrics["diagnostics"] = stroke_diagnostics(metrics)
    return {"score": scores, "strokes": strokes, "relationships": pairs}


def stroke_diagnostics(metrics):
    result = []
    if max(metrics["start_error"], metrics["end_error"]) > 8:
        result.append("endpoint_displacement")
    if metrics["abnormal_length"]:
        result.append("unusual_length_ratio")
    if (metrics["tangent_error_deg"] or 0) > 35:
        result.append("large_tangent_difference")
    if metrics["sharp_turns"] or metrics["added_self_crossings"] or metrics["seam_gap_max"] > 1e-6:
        result.append("curve_quality_issue")
    if metrics["stroke_chamfer"] > 6:
        result.append("large_centerline_error")
    return result


def variant_stats(glyph, predictions, variants, target, canonical, method, model, config, seed, samples):
    variant_scores = [canonical]
    variant_scores.extend(compare_curves(curves, target, samples)[0] for curves in variants[1:])
    samples_by_variant = [[sample_curve(curve, samples) for curve in lines] for lines in variants]
    distances = [average(np.linalg.norm(p-q, axis=1).mean() for p, q in zip(a, b))
                 for a, b in combinations(samples_by_variant, 2)]
    expected = [generate(glyph, model, method, seed, i, config.variation_strength).curves(glyph)
                for i in range(len(variants))]
    exact = all(np.array_equal(a, b) for actual, repeat in zip(variants, expected) for a, b in zip(actual, repeat))
    return {
        "samples": variant_scores, "pairwise_arc_mean_distance": average(distances),
        "min_pairwise_arc_mean_distance": min(distances, default=None),
        "closer_than_base_count": sum(s[PRIMARY] < predictions["reference"][PRIMARY] for s in variant_scores),
        "same_seed_exact": exact,
    }


def load_history(path, manifest, model_id):
    if path is None:
        return {}, None
    legacy = read_json(path)
    if legacy["split_id"] != manifest["split_id"] or legacy["model_sha256"] != model_id:
        raise ValueError("The Phase 1 report belongs to a different split or model")
    return {row["character"]: row for row in legacy["characters"]}, {"sha256": digest(path), "file": str(path)}


def compare_history(rows, methods):
    matched = [row for row in rows if row["phase1_outline_iou"]]
    if not matched:
        return None
    outline = {method: average(row["phase1_outline_iou"].get(method) for row in matched)
               for method in methods}
    centers = {method: average(row["methods"][method][PRIMARY] for row in matched)
               for method in methods}
    disagreements = {}
    for method in methods[1:]:
        decisions = [
            (row["phase1_outline_iou"][method] - row["phase1_outline_iou"]["reference"],
             row["methods"]["reference"][PRIMARY] - row["methods"][method][PRIMARY], row["character"])
            for row in matched if method in row["phase1_outline_iou"]
        ]
        disagreements[method] = {
            "outline_worse_centerline_better": [c for iou, gain, c in decisions if iou < 0 < gain],
            "outline_better_centerline_worse": [c for iou, gain, c in decisions if gain < 0 < iou],
        }
    return {
        "count": len(matched), "mean_outline_iou": outline, "mean_stroke_chamfer": centers,
        "outline_method_order": sorted(outline, key=lambda m: -(outline[m] or 0)),
        "stroke_method_order": sorted(centers, key=lambda m: centers[m]),
        "disagreement_against_reference": disagreements,
    }


def prepare_predictions(reference, manifest, model, config, methods, seed):
    # This function takes no targets, font path or alignment data as inputs.
    inputs = [(split, reference.read(character)) for split in ("train", "heldout") for character in manifest[split]]
    for split, glyph in inputs:
        predictions = {name: generate(glyph, model, name, seed) for name in methods}
        primary = methods[-1]
        variants = [predictions[primary]]
        if split == "heldout":
            variants.extend(generate(glyph, model, primary, seed, i, config.variation_strength)
                            for i in range(1, config.variants))
        yield split, glyph, predictions, variants


def group_summary(rows, methods):
    return {
        "count": len(rows),
        "by_method": {name: mean_metrics([row["methods"][name] for row in rows]) for name in methods},
    }


def summaries(rows, primary, methods, seed, acceptance):
    train = [row for row in rows if row["used_to_train"]]
    heldout = [row for row in rows if row["split"] == "heldout"]
    confidence = [row["confidence"] for row in heldout]
    errors = [row["methods"][primary][PRIMARY] for row in heldout]
    correlation = float(spearmanr(confidence, errors).statistic) if len(set(confidence)) > 1 and len(set(errors)) > 1 else None
    groups = {
        "train_used": train,
        "train_not_used": [row for row in rows if row["split"] == "train" and not row["used_to_train"]],
        "heldout_all": heldout,
        "heldout_high": [row for row in heldout if row["confidence"] >= HIGH_CONFIDENCE],
        "heldout_medium": [row for row in heldout if acceptance <= row["confidence"] < HIGH_CONFIDENCE],
        "heldout_low": [row for row in heldout if row["confidence"] < acceptance],
    }
    return {
        "groups": {name: group_summary(group, methods) for name, group in groups.items()},
        "confidence_vs_chamfer_spearman": correlation,
        "paired_distances": {
            f"{a}_minus_{b}": {metric: paired_interval(heldout, a, b, seed, metric)
                               for metric in (PRIMARY, "frechet", "arc_mean_distance")}
            for a, b in dict.fromkeys([*zip(methods[1:], methods), (primary, "reference")])
        },
        "outline_comparison": compare_history(heldout, methods),
        "variation": {
            "same_seed_exact": bool(heldout) and all(row["variants"]["same_seed_exact"] for row in heldout),
            "distinct_glyphs": sum((row["variants"]["min_pairwise_arc_mean_distance"] or 0) > 1e-6 for row in heldout),
            "mean_pairwise_arc_distance": average(row["variants"]["pairwise_arc_mean_distance"] for row in heldout),
            "mean_chamfer_penalty": average(
                row["variants"]["noncanonical_chamfer_penalty"] for row in heldout),
            "glyphs_with_extra_crossings_in_variants": [
                row["character"] for row in heldout
                if row["variants"]["crossings_added_after_sampling"] or row["variants"]["self_crossings_added_after_sampling"]
            ],
            "glyphs_with_lost_crossings_in_variants": [
                row["character"] for row in heldout
                if row["variants"]["crossings_lost_after_sampling"] or row["variants"]["self_crossings_lost_after_sampling"]
            ],
            "glyphs_with_sharp_turns_added_in_variants": [
                row["character"] for row in heldout if row["variants"]["sharp_turns_added_after_sampling"]
            ],
            "variant_scores": mean_metrics([score for row in heldout for score in row["variants"]["samples"][1:]]),
        },
    }


def export_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream = StringIO()
    if fields:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode("utf-8-sig"))


def export_tables(output, rows):
    by_glyph, by_stroke = [], []
    for row in rows:
        common = {key: row[key] for key in ("character", "split", "confidence", "used_to_train")}
        for method, scores in row["methods"].items():
            by_glyph.append({**common, "method": method, **scores})
            by_stroke.extend({**common, "method": method, **metrics,
                              "diagnostics": "|".join(metrics["diagnostics"])}
                             for metrics in row["strokes_by_method"][method])
    export_csv(output / "characters.csv", by_glyph)
    export_csv(output / "strokes.csv", by_stroke)


def evaluate_glyph(glyph, record, predictions, variant_predictions, history, model, config, split, seed, samples):
    char = glyph.character
    methods = {name: pred.curves(glyph) for name, pred in predictions.items()}
    primary = next(reversed(methods))
    target = read_target_curves(record, glyph)
    variants = [pred.curves(glyph) for pred in variant_predictions]
    baseline = compare_method(glyph, methods["reference"], target, samples)
    results = {"reference": baseline}
    results.update({name: compare_method(glyph, curves, target, samples, baseline)
                    for name, curves in methods.items() if name != "reference"})
    scores = {name: result["score"] for name, result in results.items()}
    old_estimate = history.get("alignment")
    old_difference = None
    if old_estimate:
        old = Fit.from_dict(old_estimate)
        proxy = Prediction(old.global_params, old.local_params, old.radii).curves(glyph)
        old_difference = compare_curves(proxy, target, samples)[0][PRIMARY]
    variation = variant_stats(glyph, scores, variants, target, scores[primary], primary, model, config, seed, samples)
    variation["noncanonical_chamfer_penalty"] = (
        average(s[PRIMARY] for s in variation["samples"][1:]) - scores[primary][PRIMARY]
        if len(variants) > 1 else None
    )
    variant_topology = [
        compare_curves(curves, variants[0], samples)[0] for curves in variants[1:]
    ]
    variation["crossings_added_after_sampling"] = sum(v["new_crossings"] for v in variant_topology)
    variation["self_crossings_added_after_sampling"] = sum(v["added_self_crossings"] > 0 for v in variant_topology)
    variation["crossings_lost_after_sampling"] = sum(v["missing_crossings"] for v in variant_topology)
    variation["self_crossings_lost_after_sampling"] = sum(v["missing_self_crossings"] > 0 for v in variant_topology)
    variation["sharp_turns_added_after_sampling"] = sum(v["sharp_turns"] > scores[primary]["sharp_turns"]
                                                        for v in variation["samples"][1:])
    row = {
        "character": char, "unicode": glyph_code(char), "split": split,
        "used_to_train": char in model["used_training_characters"],
        "target_status": record["status"], "confidence": record["confidence"],
        "estimator_diagnostics": record["diagnostics"], "estimator_warnings": record["warnings"],
        "legacy_estimator": old_estimate, "old_to_new_estimate_chamfer": old_difference,
        "methods": scores,
        "strokes_by_method": {name: value["strokes"] for name, value in results.items()},
        "relationships_by_method": {name: value["relationships"] for name, value in results.items()},
        "phase1_outline_iou": {name: value["iou"] for name, value in history.get("methods", {}).items() if name in methods},
        "variants": variation,
    }
    return {"row": row, "glyph": glyph, "methods": methods, "target": target, "variants": variants,
            "primary": primary}


def resampling_check(items, samples):
    dense = min(samples*2, 128)
    heldout = [row for row in items if row["row"]["split"] == "heldout"]
    changes = []
    for item in heldout:
        name = item["primary"]
        scored = compare_curves(item["methods"][name], item["target"], dense)[0]
        primary = item["row"]["methods"][name]
        changes.append({key: abs(scored[key] - primary[key])
                        for key in (PRIMARY, "frechet", "arc_mean_distance")})
    return {"samples": samples, "dense_samples": dense, "glyphs": len(heldout),
            "mean_absolute_change": mean_metrics(changes)}


def evaluate_strokes(config, manifest, targets_path, model_path, output, *,
                     legacy_path=None, samples=DEFAULT_SAMPLES, images=True):
    if not 16 <= samples <= 128:
        raise ValueError("Use 16–128 equal-arc-length samples per stroke")
    saved_model = validate_model(read_json(model_path))
    model = {**saved_model, "geometry_only": True}
    model_id = digest(model_path)
    if (model["split_id"] != manifest["split_id"] or model["writer"] != manifest["writer"]
            or not set(model["used_training_characters"]) <= set(manifest["train"])):
        raise ValueError("The model does not match the declared training split")
    seed = manifest["settings"]["seed"]
    methods = available_methods(model)
    with Reference(config.reference) as reference:
        check_manifest(manifest, reference, config)
        predictions = list(prepare_predictions(reference, manifest, model, config, methods, seed))
    bundles = {split: read_bundle(targets_path / f"{split}.json", manifest, split)
               for split in ("train", "heldout")}
    training_hash = digest(targets_path / "train.json")
    if model.get("training_geometry", {}).get("sha256", training_hash) != training_hash:
        raise ValueError("The geometry model belongs to a different training trajectory bundle")
    history, historical_source = load_history(legacy_path, manifest, model_id)
    primary = methods[-1]
    stored_predictions, items, unavailable = {}, [], []
    meta = {"reference": manifest["reference"], "writer": manifest["writer"],
            "split_id": manifest["split_id"], "model_sha256": model_id, "seed": seed,
            "training_target_sha256": training_hash,
            "heldout_target_sha256": digest(targets_path / "heldout.json")}
    for split, glyph, by_method, variants in predictions:
        character = glyph.character
        target = bundles[split]["records"][character]
        if target["status"] == "failed":
            unavailable.append({"character": character, "split": split, "reason": target["error"]})
            continue
        item = evaluate_glyph(glyph, target, by_method, variants, history.get(character, {}), model,
                              config, split, seed, samples)
        items.append(item)
        if split == "heldout":
            stored_predictions[character] = trajectory(
                glyph, by_method[primary], "generated",
                {**meta, "geometry_only": True, "method": primary}, config.writer_id)
    rows = [item["row"] for item in items]
    summary = summaries(rows, primary, methods, seed, bundles["train"]["confidence_threshold"])
    report = {
        "schema_version": 1, "kind": "plotter-stroke-evaluation", **meta,
        "actual_pen_trajectory_observed": False, "settings": manifest["settings"],
        "method": primary, "methods": list(methods), "samples_per_stroke": samples,
        "confidence_thresholds": {"accepted": bundles["train"]["confidence_threshold"], "high": HIGH_CONFIDENCE},
        "metrics_note": NOTES, "legacy_source": historical_source, "summary": summary,
        "sampling_sensitivity": resampling_check(items, samples),
        "unavailable_estimates": unavailable, "unavailable_before_split": manifest["skipped"],
        "characters": rows,
    }
    write_json(output / "report.json", report)
    write_json(output / "trajectories.json", stored_predictions)
    export_tables(output, rows)
    held = [r for r in rows if r["split"] == "heldout"]
    worst = sorted(held, key=lambda r: r["methods"][primary][PRIMARY], reverse=True)[:8]
    focus = [row for row in rows if row["character"] in "トドミすずレぬ" or row in worst]
    write_json(output / "failures.json", focus)
    if images:
        from .stroke_visuals import save_sheets

        save_sheets(output, targets_path, items, methods, meta)
    aggregate = summary["groups"]["heldout_all"]
    LOG.info("Evaluated %d held-out glyphs with %s", aggregate["count"], model_path)
    if aggregate["count"]:
        for method, result in aggregate["by_method"].items():
            print(f"{method:>16}  Chamfer={result[PRIMARY]:.3f}  Fréchet={result['frechet']:.3f}")
    return report
