"""Held-out evaluation, structural diagnostics and comparison files."""

import csv
import logging
from collections import defaultdict
from io import StringIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.distance import cdist

from .data import (
    Reference,
    WriterFont,
    atomic_bytes,
    glyph_code,
    kana_family,
    write_json,
)
from .export import (
    displacement_preview,
    export_glyph,
    preview,
    write_comparison_svg,
    write_png,
)
from .fitting import Fit, OutlineFit
from .geometry import arc_samples, evaluate, proper_crossings, sample_times
from .model import Prediction, available_methods, generate, reference_prediction, script
from .pipeline import check_manifest
from .raster import MaskTarget, binary_render

LOG = logging.getLogger(__name__)
SCORE_FIELDS = ("iou", "outline_chamfer", "outline_hd95", "outline_hausdorff",
                "mean_abs_curvature", "curvature_p95", "curvature_delta_to_reference",
                "anchor_gap_error", "crossings_retained", "connections_retained", "new_crossings",
                "self_crossings_added", "template_endpoint_displacement", "fit_centerline_proxy_distance")
PREVIEW_LABELS = {"reference_native": "KanjiVG / 3", "reference": "Ref. geometry",
                  "global": "Global affine", "stroke_geometry": "Stroke geometry", "nonlinear": "Nonlinear",
                  "structure": "Structure", "hybrid": "Hybrid regression", "estimated": "Outline fit"}


def self_crossing_count(points):
    crossings, _, _ = proper_crossings(points, points)
    indices_a, indices_b = crossings.T
    closed_joint = (indices_a == 0) & (indices_b == len(points)-2)
    if np.linalg.norm(points[0] - points[-1]) > .1:
        closed_joint[:] = False
    return int(np.count_nonzero((indices_b - indices_a > 1) & ~closed_joint))


def curvature(curves):
    values = []
    for curve in curves:
        count = max(9, int(np.linalg.norm(np.diff(curve, axis=1), axis=-1).sum()))
        d = np.diff(arc_samples(curve, count), axis=0)
        lengths = np.linalg.norm(d, axis=1)
        angles = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        values.extend(np.abs(np.diff(angles)) / np.maximum(.25, (lengths[:-1]+lengths[1:])/2))
    return float(np.mean(values)), float(np.quantile(values, .95))


def structure_metrics(glyph, curves):
    refs = [stroke.points for stroke in glyph.strokes]
    samples = [evaluate(curve, sample_times(curve)) for curve in curves]
    original_crosses, new_crosses = 0, 0
    original_crosses_retained = 0
    for i, points in enumerate(samples):
        for j in range(i+1, len(samples)):
            original = len(proper_crossings(refs[i], refs[j])[0])
            transformed = len(proper_crossings(points, samples[j])[0])
            original_crosses += original
            original_crosses_retained += min(original, transformed)
            new_crosses += max(0, transformed - original)
    gaps, connection_count, connected = [], 0, 0
    for r in glyph.relationships:
        a, b = curves[r.first], curves[r.second]
        delta = evaluate(a, r.t_first) - evaluate(b, r.t_second)
        gaps.append(np.linalg.norm(delta-r.gap))
        if r.kind == "connection":
            connection_count += 1
            distances = cdist(samples[r.first][[0, -1]], samples[r.second])
            reverse = cdist(samples[r.second][[0, -1]], samples[r.first])
            connected += min(distances.min(), reverse.min()) <= max(4.0, np.linalg.norm(r.gap)+1.5)
    reference_variation = [curvature([s.cubics])[0] for s in glyph.strokes]
    output_variation = [curvature([c])[0] for c in curves]
    mean_curvature, curve_p95 = curvature(curves)
    return {
        "stroke_count": len(curves), "order_preserved": True, "direction_inherited": True,
        "anchor_gap_error": float(np.mean(gaps)) if gaps else 0.,
        "crossings_retained": original_crosses_retained / original_crosses if original_crosses else None,
        "connections_retained": connected / connection_count if connection_count else None,
        "new_crossings": new_crosses,
        "self_crossings_added": sum(max(0, self_crossing_count(out) - self_crossing_count(ref))
                                    for out, ref in zip(samples, refs)),
        "mean_abs_curvature": mean_curvature, "curvature_p95": curve_p95,
        "curvature_delta_to_reference": float(np.mean(np.abs(np.array(output_variation)-reference_variation))),
        "template_endpoint_displacement": float(np.mean([
            np.linalg.norm(points[[0, -1]] - base[[0, -1]], axis=1).mean()
            for points, base in zip(samples, refs)
        ])),
    }


def centerline_distance(first, second):
    # A template-parametric displacement, which also penalizes motion along the curve.
    t = np.linspace(0, 1, 35)
    return float(np.mean([np.linalg.norm(evaluate(a, t) - evaluate(b, t), axis=1).mean()
                          for a, b in zip(first, second)]))


def compute_scores(glyph, prediction, target, proxy):
    curves = prediction.curves(glyph)
    mask = binary_render(curves, prediction.radii, target.resolution)
    data = target.compare(mask)
    data.update(structure_metrics(glyph, curves))
    data["fit_centerline_proxy_distance"] = centerline_distance(curves, proxy) if proxy else None
    return data


def compare_variants(glyph, row_predictions, target, proxy, canonical_scores):
    curves = [p.curves(glyph) for p in row_predictions]
    scores = [canonical_scores]
    scores.extend(compute_scores(glyph, p, target, proxy) for p in row_predictions[1:])
    distances = [centerline_distance(a, b) for i, a in enumerate(curves) for b in curves[i+1:]]
    summary = summarize(scores)
    return {"count": len(scores), "pairwise_centerline_mean": float(np.mean(distances)) if distances else 0.,
            "pairwise_centerline_min": min(distances, default=0.), "mean_scores": summary,
            "canonical_iou_minus_variant_iou": (
                float(scores[0]["iou"] - np.mean([s["iou"] for s in scores[1:]]))
                if len(scores) > 1 else None),
            "variants": scores}


def summarize(scores):
    result = {}
    for name in SCORE_FIELDS:
        values = [score[name] for score in scores if score.get(name) is not None]
        result[name] = float(np.mean(values)) if values else None
    return result


def save_comparison_pages(output, rows, metadata):
    tile = 110
    margin = 10
    font = ImageFont.load_default(size=10)
    small = ImageFont.load_default(size=9)
    panel_width = tile + margin
    for page, start in enumerate(range(0, len(rows), 7), 1):
        group = rows[start:start+7]
        labels = list(group[0][2])
        image = Image.new("RGB", (panel_width * len(labels) + 85, (tile+24)*len(group)+39), "#eff3f5")
        draw = ImageDraw.Draw(image)
        for i, label in enumerate(labels):
            draw.text((85 + i*panel_width, 11), label, fill="#173343", font=font)
        for i, (row, reference, panels) in enumerate(group):
            top = 29 + i * (tile + 24)
            code = glyph_code(row["character"])
            draw.text((9, top+9), code, fill="#173343", font=font)
            draw.text((9, top+27), row["split"], fill="#425968", font=small)
            draw.text((9, top+46), "fit pending" if row["alignment"] is None
                      else f'fit {row["alignment"]["confidence"]:.2f}', fill="#425968", font=small)
            for k, (image_cell, iou) in enumerate(panels.values()):
                left = 85 + k*panel_width
                image.paste(image_cell, (left, top))
                draw.rectangle((left-1, top-1, left+tile, top+tile), outline="#c9d3d8")
                if iou is not None:
                    draw.text((left+3, top+tile+4), f"IoU {iou:.3f}", fill="#173343", font=small)
        write_png(output / f"comparison-{page:02d}.png", image, {**metadata,
                  "glyph_attributions": [reference for _, reference, _ in group]})


def make_panels(glyph, target, fitted, predictions, variants, scores):
    size = 110
    base = reference_prediction(glyph)
    writer = Image.fromarray((~target.mask).astype(np.uint8)*255).convert("RGB")
    writer = writer.resize((size, size), Image.Resampling.LANCZOS)
    panels = {"Writer outline": (writer, None)}

    def tile(prediction):
        return preview(prediction.curves(glyph), prediction.radii, size)

    panels[PREVIEW_LABELS["reference_native"]] = (tile(base), scores["reference_native"]["iou"])
    panels["Outline fit"] = ((tile(fitted) if fitted else Image.new("RGB", (size, size), "white")),
                            scores.get("estimated", {}).get("iou"))
    for name, prediction in predictions.items():
        panels[PREVIEW_LABELS[name]] = (tile(prediction), scores[name]["iou"])
    panels["Displacement"] = (displacement_preview(glyph, variants[0], size), None)
    for i, variant in enumerate(variants[1:], 1):
        panels[f"Variant {i}"] = (tile(variant), scores[f"variant_{i}"]["iou"])
    return panels


def paired_interval(rows, first, baseline, seed, metric="iou"):
    groups = defaultdict(list)
    for row in rows:
        result, reference = row["methods"][first][metric], row["methods"][baseline][metric]
        if result is not None and reference is not None:
            groups[kana_family(row["character"])].append(result-reference)
    sums = np.array([sum(values) for values in groups.values()])
    sizes = np.array([len(values) for values in groups.values()])
    if not len(groups):
        return None
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(groups), (1500, len(groups)))
    deltas = sums[samples].sum(axis=1) / sizes[samples].sum(axis=1)
    return {"mean": float(sums.sum()/sizes.sum()), "bootstrap_95_percentile": np.quantile(deltas, [.025, .975]).tolist(),
            "glyph_families": len(groups)}


def failure_reasons(row, primary, min_confidence):
    info, scores = row["alignment"], row["methods"][primary]
    reasons = []
    if row["writer_clipped"]:
        reasons.append("writer_outline_clipped")
    if info and info["confidence"] < min_confidence:
        reasons.append("low_confidence_outline_alignment")
    if info:
        reasons.extend(info["warnings"])
        if info["metrics"]["iou"] - scores["iou"] > .22:
            reasons.append("transfer_gap_to_outline_fit")
    if scores["new_crossings"] or scores["self_crossings_added"]:
        reasons.append("new_intersections")
    if scores["crossings_retained"] is not None and scores["crossings_retained"] < 1:
        reasons.append("reference_crossing_lost")
    if scores["iou"] < row["methods"]["reference"]["iou"]:
        reasons.append("below_reference_geometry")
    return list(dict.fromkeys(reasons))


def evaluate_model(config, manifest, aligned, model, output, variants, oracle=True, comparisons=True, model_id=None):
    if (manifest["split_id"] != aligned["split_id"] or aligned.get("kind") != "plotter-alignments"
            or manifest["split_id"] != model["split_id"]
            or set(manifest["train"]) != set(aligned["records"])):
        raise ValueError("Split, alignments, and writer model must match")
    if not set(model["used_training_characters"]) <= set(manifest["train"]):
        raise ValueError("Model contains a glyph from outside the training split")
    methods = available_methods(model)
    primary = methods[-1]
    rows, visual = [], []
    writer = WriterFont(config)
    output.mkdir(parents=True, exist_ok=True)
    meta = {"writer": manifest["writer"], "ref": manifest["reference"], "split_id": manifest["split_id"],
            "model_sha256": model_id}
    with Reference(config.reference) as reference:
        check_manifest(manifest, reference, config, writer)
        for split in ("heldout", "train"):
            for index, character in enumerate(manifest[split], 1):
                glyph = reference.read(character)
                # Each generated curve is committed before this glyph's outline is accessed.
                predictions = {method: generate(glyph, model, method, config.seed) for method in methods}
                alternatives = [predictions[primary], *(
                    generate(glyph, model, primary, config.seed, n, config.variation_strength)
                    for n in range(1, variants if split == "heldout" else 1)
                )]
                try:
                    mask, clipped = writer.mask(character, config.resolution)
                except ValueError as error:
                    rows.append({"character": character, "split": split, "error": str(error)})
                    LOG.warning("Skipping evaluation of %s: %s", character, error)
                    continue
                target = MaskTarget(mask)
                fits = aligned["records"].get(character, {})
                try:
                    fitted = OutlineFit(glyph, mask).run(config.fit_iterations, config.min_confidence, clipped) if split == "heldout" and oracle else (
                        Fit.from_dict(fits["fit"]) if fits.get("fit") else None)
                except (ValueError, ArithmeticError) as error:
                    LOG.warning("Evaluation-only alignment failed for %s: %s", character, error)
                    fitted = None
                    fits = {"error": str(error)}
                inferred = (Prediction(fitted.global_params, fitted.local_params, fitted.radii, fitted.confidence)
                            if fitted else None)
                proxy = inferred.curves(glyph) if inferred else None
                scores = {name: compute_scores(glyph, pred, target, proxy) for name, pred in
                          {"reference_native": reference_prediction(glyph), **predictions}.items()}
                if inferred:
                    scores["estimated"] = compute_scores(glyph, inferred, target, proxy)
                variations = compare_variants(glyph, alternatives, target, proxy, scores[primary])
                row = {
                    "character": character, "unicode": glyph_code(character), "split": split, "script": script(character),
                    "used_to_train": character in model["used_training_characters"],
                    "writer_clipped": clipped, "alignment": fitted.to_dict() if fitted else None,
                    "alignment_error": fits.get("error"), "methods": scores, "variation": variations,
                }
                row["diagnostics"] = failure_reasons(row, primary, config.min_confidence)
                rows.append(row)
                if comparisons and split == "heldout":
                    tile_scores = {**scores, **{f"variant_{i}": score for i, score in enumerate(variations["variants"])}}
                    visual.append((row, glyph.source, make_panels(glyph, target, inferred, predictions, alternatives,
                                                                   tile_scores)))
                    if index <= 7:
                        panels = {"KanjiVG": reference_prediction(glyph)}
                        if inferred:
                            panels["Outline fit"] = inferred
                            export_glyph(output / "examples" / f"{glyph_code(character)}-estimated", glyph,
                                         inferred, ("json", "svg", "png"), "estimated", {
                                             **meta, "split": "heldout", "source": "outline-only inferred geometry",
                                             "metrics": fitted.metrics, "warnings": fitted.warnings
                                         }, manifest["writer"]["writer_id"], config.resolution)
                        panels.update({PREVIEW_LABELS[name]: pred for name, pred in predictions.items()})
                        write_comparison_svg(output / "examples" / f"{glyph_code(character)}-comparison.svg",
                                             glyph, list(panels.items()), meta)
                if index % 10 == 0:
                    LOG.info("Evaluated %d/%d %s glyphs", index, len(manifest[split]), split)
    if visual:
        save_comparison_pages(output, visual, meta)

    valid = [row for row in rows if "methods" in row]
    labels = ("reference_native", *methods, "estimated")
    subsets = {"train": [row for row in valid if row["used_to_train"]],
               "heldout": [row for row in valid if row["split"] == "heldout"]}
    summary = {}
    for label, group in subsets.items():
        summary[label] = {"count": len(group), "by_method": {
            method: summarize([row["methods"][method] for row in group if method in row["methods"]])
            for method in labels}}
        summary[label]["by_script"] = {
            label: {"count": len(part), "mean_iou": {
                name: float(np.mean([row["methods"][name]["iou"] for row in part]))
                for name in methods}}
            for label in sorted({row["script"] for row in group})
            if (part := [row for row in group if row["script"] == label])
        }
    heldout = subsets["heldout"]
    summary["heldout"]["paired_iou_deltas"] = {
        f"{a}_minus_{b}": paired_interval(heldout, a, b, config.seed)
        for a, b in zip(methods[1:], methods)
    }
    if primary == "hybrid":
        for baseline in ("reference", "stroke_geometry"):
            summary["heldout"]["paired_iou_deltas"][f"hybrid_minus_{baseline}"] = paired_interval(
                heldout, primary, baseline, config.seed)
    summary["heldout"]["variation"] = {
        "mean_pairwise_centerline_distance": float(np.mean([row["variation"]["pairwise_centerline_mean"]
                                                          for row in heldout])) if heldout else None,
        "mean_iou_drop": float(np.mean([row["variation"]["canonical_iou_minus_variant_iou"]
                                      for row in heldout])) if variants > 1 and heldout else None,
    }
    result = {
        "schema_version": 1, "kind": "plotter-evaluation", **meta,
        "settings": manifest["settings"], "available_methods": list(methods), "primary_method": primary,
        "metrics_note": {
            "distance_units": "109-unit KanjiVG writing cell",
            "reference": "native coordinates, same learned preview width as other methods",
            "reference_native": "native coordinates, original 3-unit nominal stroke width",
            "estimated": "evaluation-only outline fit for held-out characters and training alignment for used characters",
            "fit_centerline_proxy_distance": "distance to inferred curves; actual writing trajectory was not observed",
            "readability": "template order, structure and visual inspection proxies; no independent OCR or reader study",
            "variation": model["variation"]["source"],
        },
        "coverage": {"requested": len(manifest["requested"]), "skipped": manifest["skipped"],
                     "eligible": len(manifest["train"]) + len(manifest["heldout"]),
                     "training_excluded": {c: record for c, record in aligned["records"].items()
                                           if record["status"] != "accepted"}},
        "summary": summary, "characters": rows,
    }
    write_json(output / "report.json", result)
    stream = StringIO()
    table = csv.DictWriter(stream, fieldnames=["character", "unicode", "split", "script", "method",
                                               *SCORE_FIELDS, "diagnostics"])
    table.writeheader()
    for row in valid:
        for name, values in row["methods"].items():
            table.writerow({**{k: row[k] for k in ("character", "unicode", "split", "script")},
                            "method": name, **{k: values[k] for k in SCORE_FIELDS},
                            "diagnostics": "|".join(row["diagnostics"]) if name == primary else ""})
    atomic_bytes(output / "metrics.csv", stream.getvalue().encode("utf-8-sig"))
    worst = sorted(heldout, key=lambda row: row["methods"][primary]["iou"])[:8]
    write_json(output / "failures.json", [{"character": row["character"], "unicode": row["unicode"],
                                          "iou": row["methods"][primary]["iou"], "diagnostics": row["diagnostics"],
                                          "fit": row["alignment"]} for row in worst])
    return result
