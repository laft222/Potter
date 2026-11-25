"""Independent known-trajectory controls for estimator recovery and writer transfer."""

from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import Reference, write_json
from .export import write_png
from .fitting import OutlineFit, SkeletonRegistration
from .geometry import CELL, arc_samples, evaluate, sample_times
from .model import available_methods, fit_model, generate
from .raster import iou
from .stroke_data import DEFAULT_ACCEPTANCE, GeometryFit, estimate_centerline
from .stroke_evaluate import export_csv
from .stroke_metrics import (
    average,
    compare_curves,
    mean_metrics,
    pair_geometry,
    sample_curve,
)
from .stroke_visuals import stroke_tile, typography

TRAIN = "あいうえかくけこさしすせたちつてとなにねのよるケシカツトロ"
HELDOUT = "おきそぬアヌリ"
PENS = {
    "thin_round": {"radii": [.9, .9], "angle": 0, "offset": [0, 0]},
    "wide_round": {"radii": [2.9, 2.9], "angle": 0, "offset": [0, 0]},
    "angled_ellipse": {"radii": [4.2, 1.4], "angle": -28, "offset": [0, 0]},
    "offset_ellipse": {"radii": [4.2, 1.4], "angle": -28, "offset": [2.1, -1.4]},
}


def synthetic_writer(glyph):
    # Known affine and within-stroke cubic displacements. Shape labels depend on
    # the reference's position and direction by a rule defined before fitting.
    local = []
    for stroke in glyph.strokes:
        x, y = stroke.center / CELL - .5
        endpoints = arc_samples(stroke.cubics, 7)
        direction = endpoints[-1] - endpoints[0]
        u, v = direction / max(1., np.linalg.norm(direction))
        local.append([5*y + 2*u, -4*x + 2*v, 9*(abs(u)-.4), 6*v-3*x,
                      10*(.8*u-y), 7*(v+x), -6*(u+y), 9*(.5*v-x)])
    return GeometryFit(np.array([4.0, -3.0, 8.0, -5.0, 5.0, 2.5]), np.array(local), 1.)


def render_ink(curves, nib, resolution):
    scale = resolution * 3 / CELL
    size = resolution * 3
    image = Image.new("L", (size, size))
    draw = ImageDraw.Draw(image)
    theta = np.radians(nib["angle"])
    transform = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    angles = np.linspace(0, 2*np.pi, 24, endpoint=False)
    ellipse = (np.column_stack((np.cos(angles), np.sin(angles))) * nib["radii"]) @ transform.T
    for curve in curves:
        centers = evaluate(curve, sample_times(curve, .31)) + nib["offset"]
        for center in centers:
            draw.polygon([tuple(p) for p in (ellipse + center)*scale], fill=255)
    return np.asarray(image.resize((resolution, resolution), Image.Resampling.LANCZOS)) >= 128


def recovery_case(config, glyph, truth, mask):
    estimated, curves, diagnostics, warnings = estimate_centerline(
        glyph, mask, config.fit_iterations, DEFAULT_ACCEPTANCE)
    old = OutlineFit(glyph, mask).run(config.fit_iterations, config.min_confidence)
    legacy_curves = GeometryFit(old.global_params, old.local_params, old.confidence).curves(glyph)
    registration = SkeletonRegistration(glyph, mask)
    affine = registration.optimize(registration.initial(), 0, max(5, config.fit_iterations // 2))
    geometric = registration.optimize(affine, 1, max(5, config.fit_iterations // 2))
    no_local_cubic = GeometryFit(geometric[:6], geometric[6:].reshape(-1, 8), 1.).curves(glyph)
    current_scores, strokes, relations = compare_curves(curves, truth)
    old_scores, _, _ = compare_curves(legacy_curves, truth)
    baseline, _, _ = compare_curves([stroke.cubics for stroke in glyph.strokes], truth)
    return estimated, curves, {
        "confidence": estimated.confidence, "geometry_diagnostics": diagnostics,
        "warnings": warnings, "centerline_estimator": current_scores, "phase1_estimator": old_scores,
        "without_local_cubic": compare_curves(no_local_cubic, truth)[0],
        "kanjivg_baseline": baseline, "strokes": strokes, "relationships": relations,
    }


def compare_transfer(config, glyph_by_char, truth, fitted, source):
    subsets = {
        "known_curves": {c: (glyph_by_char[c], truth[c]) for c in TRAIN},
        "curves_recovered_from_thin_round_ink": {
            c: (glyph_by_char[c], fitted[c]) for c in TRAIN if fitted[c].confidence >= DEFAULT_ACCEPTANCE
        },
    }
    manifest = {"reference": source, "writer": {"writer_id": "synthetic-controlled"},
                "train": list(TRAIN), "heldout": list(HELDOUT), "split_id": "synthetic-fixed-kana-v1",
                "settings": {"seed": config.seed}}
    result, models = {}, {}
    for label, examples in subsets.items():
        model = fit_model(examples, manifest, learn_width=False)
        models[label] = model
        rows = {}
        for character in HELDOUT:
            glyph = glyph_by_char[character]
            actual = truth[character].curves(glyph)
            rows[character] = {
                method: compare_curves(generate(glyph, model, method, config.seed).curves(glyph), actual)[0]
                for method in available_methods(model)
            }
        result[label] = {"used_to_train": list(examples), "characters": rows,
                         "mean_by_method": {m: mean_metrics([row[m] for row in rows.values()])
                                            for m in available_methods(model)}}
    return result, models


def save_synthetic_image(path, examples, source):
    side, pitch, label_width = 119, 135, 102
    title_font = typography(14, True)
    small = ImageFont.load_default(size=11)
    headings = ("Known curve", "Thin round ink", "Recovered", "Angled nib ink", "Recovered",
                "Offset nib ink", "Recovered")
    image = Image.new("RGB", (label_width + pitch*len(headings), 51+(side+28)*len(examples)), "#eef3f5")
    draw = ImageDraw.Draw(image)
    for i, heading in enumerate(headings):
        draw.text((label_width+i*pitch, 13), heading, fill="#1a3545", font=title_font)
    for row, (character, record) in enumerate(examples.items()):
        top = 39+row*(side+28)
        draw.text((12, top+27), character, fill="#1a3545", font=typography(24, True))
        image.paste(stroke_tile(record["curves"], side), (label_width, top))
        for col, label in enumerate(("thin_round", "angled_ellipse", "offset_ellipse")):
            mask, curves, score = record[label]
            pos = label_width + (1+col*2)*pitch
            tile = Image.fromarray((~mask).astype(np.uint8)*255).convert("RGB")
            image.paste(tile.resize((side, side), Image.Resampling.LANCZOS), (pos, top))
            image.paste(stroke_tile(curves, side, overlay=record["curves"]), (pos+pitch, top))
            draw.text((pos+pitch, top+side+4), f"Chamfer {score:.2f}", font=small, fill="#1a3545")
    write_png(path, image, {"reference": source, "ground_truth": "known synthetic curves",
                            "overlays": "known geometry in gray, recovered in blue"})


def validate_synthetic(config, output):
    with Reference(config.reference) as reference:
        glyphs = {c: reference.read(c) for c in TRAIN + HELDOUT}
        source = reference.source
    ground_truth = {c: synthetic_writer(glyph) for c, glyph in glyphs.items()}
    transfer_fits, summaries, visuals, rows = {}, {}, {}, []
    for character, glyph in glyphs.items():
        truth = ground_truth[character].curves(glyph)
        same_geometry_chamfer = compare_curves(truth, truth)[0]["stroke_chamfer"]
        masks = {name: render_ink(truth, pen, config.resolution) for name, pen in PENS.items()}
        if character in "ぬすト":
            visuals[character] = {"curves": truth}
        reference_crossings = sum(len(pair_geometry(sample_curve(a), sample_curve(b))[1])
                                  for a, b in combinations(truth, 2))
        for name, mask in masks.items():
            fit, curves, result = recovery_case(config, glyph, truth, mask)
            if name == "thin_round":
                transfer_fits[character] = fit
            if character in visuals:
                visuals[character][name] = (mask, curves, result["centerline_estimator"]["stroke_chamfer"])
            rows.append({"character": character, "pen": name, "truth_crossings": reference_crossings,
                         "same_geometry_ink_iou": iou(masks["thin_round"], mask),
                         "same_geometry_stroke_chamfer": same_geometry_chamfer, **result})
    for label in PENS:
        selected = [row for row in rows if row["pen"] == label]
        crossed = [r for r in selected if r["truth_crossings"]]
        summaries[label] = {
            "count": len(selected), "glyphs_with_truth_crossings": len(crossed),
            "same_geometry_ink_iou": average(r["same_geometry_ink_iou"] for r in selected),
            "same_geometry_stroke_chamfer": average(r["same_geometry_stroke_chamfer"] for r in selected),
            "centerline_estimator": mean_metrics([r["centerline_estimator"] for r in selected]),
            "phase1_estimator": mean_metrics([r["phase1_estimator"] for r in selected]),
            "without_local_cubic": mean_metrics([r["without_local_cubic"] for r in selected]),
            "kanjivg_baseline": mean_metrics([r["kanjivg_baseline"] for r in selected]),
            "crossing_glyphs": mean_metrics([r["centerline_estimator"] for r in crossed]),
        }
    transfer, models = compare_transfer(config, glyphs, ground_truth, transfer_fits, source)
    write_json(output / "report.json", {
        "schema_version": 1, "kind": "plotter-independent-synthetic-validation", "reference": source,
        "observed_human_pen_trajectory": False, "ground_truth": "known parametric synthetic trajectories",
        "pens": PENS, "seed": config.seed, "train": list(TRAIN), "heldout": list(HELDOUT),
        "summary_by_nib": summaries, "transfer": transfer, "cases": rows,
    })
    write_json(output / "known-curves.json", {
        "reference": source, "kind": "synthetic",
        "curves": {c: [curve.tolist() for curve in f.curves(glyphs[c])] for c, f in ground_truth.items()},
    })
    for name, model in models.items():
        write_json(output / f"model-{name}.json", model)
    export_csv(output / "recovery.csv", [
        {"character": row["character"], "pen": row["pen"], "truth_crossings": row["truth_crossings"],
         "same_geometry_ink_iou": row["same_geometry_ink_iou"],
         "same_geometry_stroke_chamfer": row["same_geometry_stroke_chamfer"], "confidence": row["confidence"],
         "phase1_estimator_chamfer": row["phase1_estimator"]["stroke_chamfer"],
         "without_local_cubic_chamfer": row["without_local_cubic"]["stroke_chamfer"], **row["centerline_estimator"]}
        for row in rows
    ])
    save_synthetic_image(output / "recovery.png", visuals, source)
