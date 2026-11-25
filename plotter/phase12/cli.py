"""Commands for the stroke-only kana benchmark and writer adaptation."""

from pathlib import Path

from .data import settings_from
from .model import METHODS


def add_phase12(parsers):
    parser = parsers.add_parser("phase12", help="Learn shared kana deformations and adapt them to a new writer")
    parser.add_argument("--settings", type=Path, default=Path("phase12.toml"))
    parser.add_argument("--results", type=Path, help="Override the Phase 1.2 experiment directory")
    commands = parser.add_subparsers(dest="kana_action", required=True)
    commands.add_parser("prepare", help="Build geometry-only labels from configured fonts and pen samples")
    commands.add_parser("benchmark", help="Train and compare shared methods on held-out kana and writers")
    adapt = commands.add_parser("adapt", help="Extract a writer embedding from a font or ordered pen samples")
    adapt.add_argument("--population", type=Path)
    source = adapt.add_mutually_exclusive_group(required=True)
    source.add_argument("--font", type=Path)
    source.add_argument("--samples", type=Path)
    adapt.add_argument("--characters")
    adapt.add_argument("--writer")
    adapt.add_argument("--method", choices=METHODS)
    adapt.add_argument("--out", type=Path, required=True)
    generate = commands.add_parser("generate", help="Export kana text as SVG, JSON and PNG")
    text = generate.add_mutually_exclusive_group(required=True)
    text.add_argument("--text")
    text.add_argument("--text-file", type=Path)
    generate.add_argument("--profile", type=Path)
    generate.add_argument("--population", type=Path)
    generate.add_argument("--seed", type=int)
    generate.add_argument("--variants", type=int, default=4)
    generate.add_argument("--columns", type=int, default=22)
    generate.add_argument("--strength", type=float, default=.65)
    generate.add_argument("--out", type=Path, required=True)
    image = commands.add_parser("sheet", help="Compare the reference, estimated strokes and generated variations")
    image.add_argument("--population", type=Path)
    image.add_argument("--profile", type=Path)
    image.add_argument("--characters", default="すずトドミあぬ")
    image.add_argument("--out", type=Path, required=True)


def output_path(settings, path):
    resolved = path.resolve()
    root = settings.location / "runs"
    if any(resolved.is_relative_to(root / name) for name in ("phase1", "phase1.1", "ballpoint", "smoke")):
        raise ValueError("Choose a separate output path for Phase 1.2")
    return resolved


def dispatch_phase12(args):
    settings = settings_from(args.settings, args.results)
    if args.kana_action == "prepare":
        from .data import prepare_fonts

        prepare_fonts(settings)
    elif args.kana_action == "benchmark":
        from .benchmark import benchmark

        benchmark(settings)
    else:
        from .outputs import generate_text, model_sheet, writer_profile

        population = args.population or settings.output / "population.json"
        out = output_path(settings, args.out)
        if args.kana_action == "adapt":
            return writer_profile(settings, population, out, font=args.font, observed=args.samples,
                                  characters=args.characters, writer_id=args.writer, method=args.method)
        profile = args.profile or settings.output / "profiles" / f"{settings.deployment_writer}.json"
        if args.kana_action == "generate":
            text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
            seed = settings.seed if args.seed is None else args.seed
            return generate_text(settings, population, profile, text, out,
                                 seed=seed, variants=args.variants, columns=args.columns, strength=args.strength)
        return model_sheet(settings, population, profile, out, args.characters)
