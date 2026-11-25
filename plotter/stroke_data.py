"""Stage A centerline estimation and the Stage B training-data boundary."""

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations, repeat
from pathlib import Path

import numpy as np
from PIL import Image

from .data import Reference, WriterFont, digest, glyph_code, read_json, write_json
from .export import write_png
from .fitting import SkeletonRegistration
from .geometry import arc_samples, deform
from .model import fit_model
from .pipeline import check_manifest
from .raster import at_points
from .stroke_metrics import curve_length, curve_quality, pair_geometry

LOG = logging.getLogger(__name__)
ESTIMATOR = "template-skeleton-registration-v1"
DEFAULT_ACCEPTANCE = .50
HIGH_CONFIDENCE = .70


@dataclass(frozen=True)
class GeometryFit:
    global_params: np.ndarray
    local_params: np.ndarray
    confidence: float

    def curves(self, glyph):
        return [deform(stroke, self.global_params, delta)
                for stroke, delta in zip(glyph.strokes, self.local_params)]


def crossing_count(points):
    return sum(len(pair_geometry(a, b)[1]) for a, b in combinations(points, 2))


def skeletal_summary(forward, reverse):
    return {
        "skeletal_chamfer": float((forward.mean() + reverse.mean()) * .5),
        "path_to_skeleton_p90": float(np.quantile(forward, .9)),
        "skeleton_to_path_p90": float(np.quantile(reverse, .9)),
        "skeleton_covered_within_3": float(np.mean(reverse <= 3)),
    }


def assess_candidate(registration, params, reference_crossings):
    glyph = registration.glyph
    fit = GeometryFit(params[:6], params[6:].reshape(-1, 8), 0)
    curves = fit.curves(glyph)
    samples = [arc_samples(curve, 48) for curve in curves]
    qualities = [curve_quality(curve, points, curve_length(curve))
                 for curve, points in zip(curves, samples)]
    metrics = skeletal_summary(*registration.distances(params))
    inter_crossings = crossing_count(samples)
    metrics["new_template_crossings"] = max(0, inter_crossings - reference_crossings)
    metrics["missing_template_crossings"] = max(0, reference_crossings - inter_crossings)
    for key in ("sharp_turns", "self_crossings", "turn_reversals"):
        metrics[key] = sum(quality[key] for quality in qualities)
    score = (metrics["skeletal_chamfer"] + .12 * metrics["skeleton_to_path_p90"]
             + .08 * metrics["path_to_skeleton_p90"]
             + .2 * (metrics["new_template_crossings"] + metrics["missing_template_crossings"]))
    return score, fit, curves, samples, metrics


def estimate_centerline(glyph, mask, iterations, acceptance=DEFAULT_ACCEPTANCE, clipped=False):
    registration = SkeletonRegistration(glyph, mask)
    reference_points = [arc_samples(stroke.cubics, 48) for stroke in glyph.strokes]
    count = crossing_count(reference_points)
    initial = assess_candidate(registration, np.zeros(registration.column_count), count)[-1]
    options = [assess_candidate(registration, params, count) for params in registration.candidates(iterations)]
    labels = ("affine", "stroke_geometry", "nonlinear_blend", "nonlinear")
    winner = int(np.argmin([candidate[0] for candidate in options]))
    _, fit, curves, samples, metrics = options[winner]
    metrics["candidate"] = labels[winner]
    metrics["reference_skeletal_chamfer"] = initial["skeletal_chamfer"]
    metrics["skeletal_gain_over_reference"] = initial["skeletal_chamfer"] - metrics["skeletal_chamfer"]
    metrics["per_stroke"] = []
    for stroke, curve, points in zip(glyph.strokes, curves, samples):
        geometry = curve_quality(curve, points, curve_length(curve))
        nearest = registration.anchor_tree.query(points)[0]
        endpoints = nearest[[0, -1]]
        geometry.update({
            "stroke_id": stroke.id, "outside_ink_fraction": float(np.mean(at_points(mask.astype(float), points) < .5)),
            "start_nearest_skeleton": float(endpoints[0]), "end_nearest_skeleton": float(endpoints[1]),
            "skeleton_mean_distance": float(nearest.mean()),
        })
        metrics["per_stroke"].append(geometry)
    metrics["outside_ink_fraction"] = float(np.mean(
        [stroke["outside_ink_fraction"] for stroke in metrics["per_stroke"]]))
    metrics["max_endpoint_to_skeleton"] = max(max(s["start_nearest_skeleton"], s["end_nearest_skeleton"])
                                               for s in metrics["per_stroke"])
    confidence = float(np.exp(-metrics["skeletal_chamfer"]/4.5 - metrics["skeleton_to_path_p90"]/24)
                       * np.sqrt(metrics["skeleton_covered_within_3"]))
    warnings = []
    if clipped:
        confidence *= .7
        warnings.append("outline_clipped")
    if confidence < acceptance:
        warnings.append("low_alignment_confidence")
    if metrics["skeleton_to_path_p90"] > 7:
        warnings.append("uncovered_skeleton_branch")
    if metrics["path_to_skeleton_p90"] > 5 or metrics["outside_ink_fraction"] > .12:
        warnings.append("trajectory_far_from_ink_or_skeleton")
    if metrics["max_endpoint_to_skeleton"] > 5:
        warnings.append("ambiguous_endpoint")
    if metrics["new_template_crossings"] or metrics["missing_template_crossings"]:
        warnings.append("crossing_topology_changed")
    if metrics["sharp_turns"] > initial["sharp_turns"] or metrics["turn_reversals"] > initial["turn_reversals"] + 2:
        warnings.append("new_sharp_turn_or_oscillation")
    if metrics["self_crossings"] != initial["self_crossings"]:
        warnings.append("self_crossing_topology_changed")
    fit = GeometryFit(fit.global_params, fit.local_params, confidence)
    return fit, curves, metrics, warnings


def estimate_record(glyph, mask, iterations, acceptance, clipped=False):
    fit, curves, diagnostics, warnings = estimate_centerline(glyph, mask, iterations, acceptance, clipped)
    return {
        "kind": "estimated", "observation": "static_outline_proxy",
        "status": "accepted" if fit.confidence >= acceptance else "low_confidence",
        "confidence": fit.confidence, "warnings": warnings, "diagnostics": diagnostics,
        "coordinates": "kanjivg_109_top_left",
        "matched_deformation": {"global": fit.global_params.tolist(), "local": fit.local_params.tolist()},
        "strokes": [{"stroke_id": stroke.id, "order": i + 1, "direction": "start_to_end",
                     "start": c[0, 0].tolist(), "end": c[-1, -1].tolist(), "cubics": c.tolist()}
                    for i, (stroke, c) in enumerate(zip(glyph.strokes, curves))],
    }


def read_target_curves(record, glyph):
    strokes = record["strokes"]
    if len(strokes) != len(glyph.strokes) or not strokes:
        raise ValueError(f"Invalid number of strokes in target for {glyph.character}")
    curves = []
    for i, (saved, ref) in enumerate(zip(strokes, glyph.strokes), 1):
        if (saved["stroke_id"], saved["order"], saved["direction"]) != (ref.id, i, "start_to_end"):
            raise ValueError(f"Invalid correspondence or order in target for {glyph.character}")
        curve = np.asarray(saved["cubics"], dtype=float)
        if curve.shape != ref.cubics.shape or not np.isfinite(curve).all():
            raise ValueError(f"Invalid target control points for {glyph.character}")
        if (not np.allclose(curve[:-1, 3], curve[1:, 0], rtol=0, atol=1e-7)
                or not np.allclose(saved["start"], curve[0, 0], rtol=0, atol=1e-7)
                or not np.allclose(saved["end"], curve[-1, -1], rtol=0, atol=1e-7)):
            raise ValueError(f"Invalid target endpoints for {glyph.character}")
        curves.append(curve)
    return curves


def geometry_fit(record, glyph):
    # The regularized correspondence solver already identified the transformation.
    # Validate it against the saved target curves before using it as a learning label.
    curves = read_target_curves(record, glyph)
    params = record["matched_deformation"]
    global_params = np.asarray(params["global"], dtype=float)
    local_params = np.asarray(params["local"], dtype=float)
    confidence = float(record["confidence"])
    if global_params.shape != (6,) or local_params.shape != (len(curves), 8) or not 0 <= confidence <= 1:
        raise ValueError(f"Invalid matched deformation for {glyph.character}")
    fit = GeometryFit(global_params, local_params, confidence)
    if any(not np.allclose(a, b, rtol=0, atol=1e-7) for a, b in zip(fit.curves(glyph), curves)):
        raise ValueError(f"Matched deformation does not reproduce the target strokes for {glyph.character}")
    return fit


_worker = None


def init_estimator(config, acceptance):
    global _worker
    _worker = (Reference(config.reference), WriterFont(config), config, acceptance)


def estimate_one(character, worker=None):
    reference, writer, config, acceptance = worker or _worker
    try:
        mask, clipped = writer.mask(character, config.resolution)
        record = estimate_record(reference.read(character), mask, config.fit_iterations, acceptance, clipped)
        return character, record, mask
    except (ValueError, ArithmeticError) as error:
        return character, {"kind": "estimated", "status": "failed", "error": str(error)}, None


def bundle(split, manifest, acceptance, records):
    return {
        "kind": "plotter-estimated-strokes", "schema_version": 1, "estimator": ESTIMATOR,
        "split": split, "split_id": manifest["split_id"], "writer": manifest["writer"],
        "reference": manifest["reference"], "settings": manifest["settings"],
        "confidence_threshold": acceptance, "actual_pen_trajectory_observed": False,
        "records": records,
    }


def estimate_dataset(config, manifest, output, acceptance=DEFAULT_ACCEPTANCE):
    if not 0 <= acceptance <= 1:
        raise ValueError("The confidence threshold must be in [0, 1]")
    with Reference(config.reference) as reference:
        writer = WriterFont(config)
        check_manifest(manifest, reference, config, writer)
        work = [c for split in ("train", "heldout") for c in manifest[split]]

        def collect(results):
            records = {}
            for character, record, mask in results:
                if mask is not None:
                    relpath = f"outline/{glyph_code(character)}.png"
                    write_png(output / relpath, Image.fromarray((~mask).astype(np.uint8)*255))
                    record["outline_preview"] = relpath
                else:
                    LOG.warning("Could not estimate %s: %s", character, record["error"])
                records[character] = record
            return records

        if config.jobs == 1:
            records = collect(map(estimate_one, work, repeat((reference, writer, config, acceptance))))
        else:
            with ProcessPoolExecutor(max_workers=config.jobs, initializer=init_estimator,
                                     initargs=(config, acceptance)) as executor:
                records = collect(executor.map(estimate_one, work))
    for split in ("train", "heldout"):
        selected = {c: records[c] for c in manifest[split]}
        write_json(output / f"{split}.json", bundle(split, manifest, acceptance, selected))
        LOG.info("Estimated %s strokes: %d accepted, %d low confidence, %d failed", split,
                 *(sum(r["status"] == status for r in selected.values())
                   for status in ("accepted", "low_confidence", "failed")))


def read_bundle(path, manifest, split):
    result = read_json(path)
    if (result.get("kind") != "plotter-estimated-strokes" or result.get("schema_version") != 1
            or result.get("estimator") != ESTIMATOR or result.get("split") != split
            or result.get("split_id") != manifest["split_id"]
            or result.get("writer") != manifest["writer"]
            or result.get("reference") != manifest["reference"]
            or result.get("settings") != manifest["settings"]
            or set(result["records"]) != set(manifest[split])):
        raise ValueError(f"Target bundle does not match the declared {split} split")
    return result


def train_strokes(config, manifest, training_path):
    training = read_bundle(training_path, manifest, "train")
    with Reference(config.reference) as reference:
        check_manifest(manifest, reference, config)
        examples = {}
        for character in manifest["train"]:
            record = training["records"][character]
            if record["status"] == "accepted":
                if record["confidence"] < training["confidence_threshold"]:
                    raise ValueError(f"Accepted record below the training confidence threshold: {character}")
                glyph = reference.read(character)
                examples[character] = (glyph, geometry_fit(record, glyph))
    model = fit_model(examples, manifest, learn_width=False)
    model["training_geometry"] = {"estimator": ESTIMATOR, "sha256": digest(Path(training_path)),
                                  "minimum_confidence": training["confidence_threshold"]}
    return model
