"""Command-line interface for the Phase 1 pipeline."""

import argparse
import json
import logging
import sys
from pathlib import Path
from urllib.error import URLError
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from fontTools.ttLib import TTLibError

from . import __version__
from .data import (
    Reference,
    character_sequence,
    config_from,
    digest,
    fetch,
    glyph_code,
    read_json,
    write_json,
)
from .evaluation import evaluate_model
from .export import export_glyph
from .model import (
    METHODS,
    available_methods,
    generate,
    reference_prediction,
    validate_model,
)
from .pipeline import fit_training, inspect_sources, prepare, train

LOG = logging.getLogger(__name__)
FORMATS = ("svg", "json", "png")


def formats_arg(text):
    formats = tuple(dict.fromkeys(text.lower().split(",")))
    if not formats or set(formats).difference(FORMATS):
        raise argparse.ArgumentTypeError("Formats must be a comma-separated list of svg,json,png")
    return formats


def glyph_args(parser, model=False):
    parser.add_argument("text", help="Unicode glyphs, each exported in its own writing cell")
    parser.add_argument("--out", type=Path, help="Output directory")
    parser.add_argument("--formats", type=formats_arg, default=FORMATS)
    if model:
        parser.add_argument("--model", type=Path, help="Path to a learned model JSON")
        parser.add_argument("--method", choices=METHODS)
        parser.add_argument("--seed", type=int)
        parser.add_argument("--variants", type=int, help="Total outputs per glyph including the canonical one")
        parser.add_argument("--strength", type=float)


def build_parser():
    parser = argparse.ArgumentParser(prog="plotter", description=__doc__)
    parser.add_argument("--config", default="experiment.toml", help="TOML configuration")
    parser.add_argument("--verbose", action="store_true", help="Show detailed logs and exceptions")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="Download and verify pinned KanjiVG and writer assets")
    inspect = sub.add_parser("inspect", help="Inspect source provenance and kana coverage")
    inspect.add_argument("--reference-only", action="store_true")
    sub.add_parser("prepare", help="Create a split manifest without rasterizing writer glyphs")
    sub.add_parser("fit", help="Align training glyphs and save deformation parameters")
    training = sub.add_parser("train", help="Train and save a writer model")
    training.add_argument("--statistics-only", action="store_true")
    training.add_argument("--model", type=Path, help="Output model JSON path")
    glyph_args(sub.add_parser("reference", help="Export reference strokes"), model=False)
    glyph_args(sub.add_parser("generate", help="Generate ordered strokes without loading a writer font"), model=True)
    evaluate = sub.add_parser("evaluate", help="Compare stages on train and held-out glyphs")
    evaluate.add_argument("--out", type=Path)
    evaluate.add_argument("--model", type=Path)
    evaluate.add_argument("--variants", type=int)
    evaluate.add_argument("--no-oracle", action="store_true", help="Skip evaluation-only fitting for held-out glyphs")
    evaluate.add_argument("--no-comparisons", action="store_true", help="Skip visual comparison files")
    run = sub.add_parser("run", help="Prepare, fit, train, and evaluate using the configuration")
    run.add_argument("--example", help="Also export generated glyphs for this text")
    estimate = sub.add_parser("estimate-strokes", help="Estimate and save curves from static font outlines")
    estimate.add_argument("--manifest", type=Path)
    estimate.add_argument("--out", type=Path, required=True)
    estimate.add_argument("--min-confidence", type=float, default=.50)
    stroke_train = sub.add_parser("train-strokes", help="Train the existing deformation model on stored training curves")
    stroke_train.add_argument("--manifest", type=Path)
    stroke_train.add_argument("--targets", type=Path, required=True, help="Stage A output directory")
    stroke_train.add_argument("--out", type=Path, required=True, help="Directory for the geometry-only model")
    stroke_eval = sub.add_parser("evaluate-strokes", help="Compare predictions with stored centerlines")
    stroke_eval.add_argument("--manifest", type=Path)
    stroke_eval.add_argument("--targets", type=Path, required=True, help="Stage A output directory")
    stroke_eval.add_argument("--model", type=Path)
    stroke_eval.add_argument("--out", type=Path, required=True)
    stroke_eval.add_argument("--legacy-report", type=Path, help="Optional Phase 1 report for same-model comparisons")
    stroke_eval.add_argument("--samples", type=int, default=48, help="Equal arc-length samples per stroke")
    stroke_eval.add_argument("--no-images", action="store_true")
    synthetic = sub.add_parser("validate-stroke-estimation", help="Check recovery and transfer on known curves")
    synthetic.add_argument("--out", type=Path, required=True)
    from .phase12.cli import add_phase12
    from .phase13.cli import add_phase13
    from .phase14.cli import add_phase14
    from .phase2.cli import add_phase2
    from .phase21.cli import add_phase21
    from .phase22.server import build_parser as add_phase22
    from .phase23.cli import add_phase23
    from .phase24.cli import add_phase24
    from .phase25.cli import add_phase25
    from .phase26.cli import add_phase26
    from .phase27.cli import add_phase27
    from .phase28.cli import add_phase28
    from .phase29.cli import add_phase29
    from .phase30.cli import add_phase30
    from .phase31.cli import add_phase31
    from .phase32.cli import add_phase32
    from .phase33.cli import add_phase33

    add_phase12(sub)
    add_phase13(sub)
    add_phase14(sub)
    add_phase2(sub)
    add_phase21(sub)
    add_phase22(sub)
    add_phase23(sub)
    add_phase24(sub)
    add_phase25(sub)
    add_phase26(sub)
    add_phase27(sub)
    add_phase28(sub)
    add_phase29(sub)
    add_phase30(sub)
    add_phase31(sub)
    add_phase32(sub)
    add_phase33(sub)
    return parser


def validate_variants(number):
    if not 1 <= number <= 64:
        raise ValueError("Variant count must be between 1 and 64")
    return number


def export_text(config, text, out, formats, model=None, model_id=None, method=None,
                seed=None, variants=None, strength=None):
    chars = character_sequence(text)
    if not chars:
        raise ValueError("Supply at least one character")
    seed = config.seed if seed is None else seed
    variants = validate_variants(config.variants if variants is None else variants) if model else 1
    strength = config.variation_strength if strength is None else strength
    if seed < 0 or not 0 <= strength <= 2:
        raise ValueError("Seed must be nonnegative and strength between 0 and 2")
    if model:
        method = method or available_methods(model)[-1]
        if method not in available_methods(model):
            raise ValueError(f"Method unavailable in this model: {method}")
    log = []
    with Reference(config.reference) as reference:
        glyphs = [reference.read(c) for c in chars]
        for i, glyph in enumerate(glyphs, 1):
            for variant in range(variants):
                if model:
                    prediction = generate(glyph, model, method, seed, variant, strength)
                    writer_id = model["writer"]["writer_id"]
                    provenance = {"method": method, "model_sha256": model_id, "split_id": model["split_id"],
                                  "seed": seed, "variant": variant, "variation_strength": strength,
                                  "variation_source": model["variation"]["source"], "writer": model["writer"],
                                  "used_to_train": glyph.character in model["used_training_characters"]}
                    if model.get("geometry_only"):
                        provenance["geometry_only"] = True
                    kind = "generated"
                else:
                    prediction, writer_id, provenance, kind = reference_prediction(glyph), None, {}, "reference"
                stem = out / f"{i:03d}-{glyph_code(glyph.character)}-v{variant:02d}"
                export_glyph(stem, glyph, prediction, formats, kind, provenance, writer_id, config.resolution)
                log.append({"text_index": i-1, "character": glyph.character, "variant": variant,
                            "files": {fmt: stem.with_suffix("." + fmt).name for fmt in formats}})
    write_json(out / "index.json", {"schema_version": 1, "model_sha256": model_id,
                                    "reference": reference.source, "glyphs": log})
    LOG.info("Exported %d glyph trajectories to %s", len(log), out)


def path_to_model(config, explicit=None, statistics_only=False):
    return explicit or config.output / ("stats-model.json" if statistics_only else "model.json")


def print_summary(report):
    for split, group in report["summary"].items():
        ious = [f"{name}={values['iou']:.3f}" for name, values in group["by_method"].items()
                if values["iou"] is not None]
        print(f"{split} ({group['count']})  " + "  ".join(ious))


def dispatch(args):
    if args.command == "phase33":
        from .phase33.evaluate import run

        return run(args.config, args.workers)
    if args.command == "phase32":
        from .phase32.cli import dispatch_phase32

        return dispatch_phase32(args)
    if args.command == "phase31":
        from .phase31.cli import dispatch_phase31

        return dispatch_phase31(args)
    if args.command == "phase30":
        from .phase30.cli import dispatch_phase30

        return dispatch_phase30(args)
    if args.command == "phase29":
        from .phase29.cli import dispatch_phase29

        return dispatch_phase29(args)
    if args.command == "phase28":
        from .phase28.cli import dispatch_phase28

        return dispatch_phase28(args)
    if args.command == "phase27":
        from .phase27.cli import dispatch_phase27

        return dispatch_phase27(args)
    if args.command == "phase26":
        from .phase26.cli import dispatch_phase26

        return dispatch_phase26(args)
    if args.command == "phase25":
        from .phase25.cli import dispatch_phase25

        return dispatch_phase25(args)
    if args.command == "phase24":
        from .phase24.cli import dispatch_phase24

        return dispatch_phase24(args)
    if args.command == "phase23":
        from .phase23.cli import dispatch_phase23

        return dispatch_phase23(args)
    if args.command == "phase22":
        from .phase22.server import dispatch as dispatch_phase22

        return dispatch_phase22(args)
    if args.command == "phase21":
        from .phase21.cli import dispatch_phase21

        dispatch_phase21(args)
        return
    if args.command == "phase2":
        from .phase2.cli import dispatch_phase2

        dispatch_phase2(args)
        return
    if args.command == "phase14":
        from .phase14.cli import dispatch_phase14

        dispatch_phase14(args)
        return
    if args.command == "phase12":
        from .phase12.cli import dispatch_phase12

        dispatch_phase12(args)
        return
    if args.command == "phase13":
        from .phase13.cli import dispatch_phase13

        dispatch_phase13(args)
        return
    config = config_from(args.config)
    output = config.output
    split_file = output / "split.json"
    fits_file = output / "alignments.json"
    command = args.command
    if command in {"estimate-strokes", "train-strokes", "evaluate-strokes", "validate-stroke-estimation"}:
        dispatch_strokes(args, config, split_file)
        return
    if command == "fetch":
        fetch(config.reference, config.font, config.preset)
        LOG.info("Reference ready at %s", config.reference)
        if config.font:
            LOG.info("Writer font path %s", config.font)
    if command == "inspect":
        print(json.dumps(inspect_sources(config, not args.reference_only), ensure_ascii=False, indent=2))
    if command == "reference":
        export_text(config, args.text, args.out or output / "reference", args.formats)
    if command == "generate":
        path = path_to_model(config, args.model)
        model = validate_model(read_json(path))
        export_text(config, args.text, args.out or output / "generated", args.formats, model, digest(path),
                    args.method, args.seed, args.variants, args.strength)
    if command in {"prepare", "run"}:
        manifest = prepare(config)
        write_json(split_file, manifest)
    if command in {"fit", "run"}:
        manifest = read_json(split_file)
        aligned = fit_training(config, manifest)
        write_json(fits_file, aligned)
    if command in {"train", "run"}:
        manifest = read_json(split_file)
        aligned = read_json(fits_file)
        stats = getattr(args, "statistics_only", False)
        model = train(config, manifest, aligned, stats)
        path = path_to_model(config, getattr(args, "model", None), stats)
        write_json(path, model)
        LOG.info("Saved model %s", path)
    if command in {"evaluate", "run"}:
        manifest = read_json(split_file)
        aligned = read_json(fits_file)
        path = path_to_model(config, getattr(args, "model", None))
        model = validate_model(read_json(path))
        variants = getattr(args, "variants", None)
        variants = validate_variants(config.variants if variants is None else variants)
        report = evaluate_model(config, manifest, aligned, model, getattr(args, "out", None) or output / "evaluation",
                                variants, oracle=not getattr(args, "no_oracle", False),
                                comparisons=not getattr(args, "no_comparisons", False), model_id=digest(path))
        print_summary(report)
        if command == "run" and args.example:
            export_text(config, args.example, output / "generated", FORMATS, model, digest(path))


def dispatch_strokes(args, config, split_file):
    from .stroke_data import estimate_dataset, train_strokes

    destination = args.out.resolve()
    if destination.is_relative_to(config.output.resolve()):
        raise ValueError("Choose a separate Phase 1.1 output outside the Phase 1 run directory")
    if args.command == "validate-stroke-estimation":
        from .stroke_synthetic import validate_synthetic

        validate_synthetic(config, destination)
        return
    manifest = read_json(args.manifest or split_file)
    if args.command == "estimate-strokes":
        estimate_dataset(config, manifest, destination, args.min_confidence)
    elif args.command == "train-strokes":
        model = train_strokes(config, manifest, args.targets / "train.json")
        write_json(destination / "model.json", model)
    else:
        from .stroke_evaluate import evaluate_strokes

        model_path = path_to_model(config, args.model)
        historical = args.legacy_report
        if historical is None and args.model is None:
            previous = config.output / "evaluation" / "report.json"
            historical = previous if previous.exists() else None
        evaluate_strokes(config, manifest, args.targets, model_path, destination,
                         legacy_path=historical, samples=args.samples, images=not args.no_images)


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        dispatch(args)
    except (OSError, ValueError, KeyError, TypeError, URLError, ParseError, BadZipFile, TTLibError) as error:
        if args.verbose:
            LOG.exception("Command failed")
        else:
            print(f"plotter: {error}", file=sys.stderr)
        return 2
    return 0
