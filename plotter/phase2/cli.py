"""Phase 2 commands for kanji preparation, benchmarks, generation and adaptation."""

from pathlib import Path

from .model import METHODS


def add_phase2(parsers):
    parser = parsers.add_parser(
        "phase2", help="Train and generate ordered Jōyō kanji strokes"
    )
    parser.add_argument("--settings", type=Path, default=Path("phase2.toml"))
    parser.add_argument("--results", type=Path)
    commands = parser.add_subparsers(dest="kanji_action", required=True)
    commands.add_parser(
        "prepare",
        help="Estimate and save separate training, validation and test targets",
    )
    commands.add_parser(
        "benchmark",
        help="Fit the personal and shared models and compare on locked splits",
    )
    generate = commands.add_parser(
        "generate", help="Generate mixed kanji and kana as SVG, JSON and PNG"
    )
    text = generate.add_mutually_exclusive_group(required=True)
    text.add_argument("--text")
    text.add_argument("--text-file", type=Path)
    generate.add_argument("--variants", type=int, default=4)
    generate.add_argument("--seed", type=int)
    generate.add_argument("--strength", type=float, default=0.46)
    generate.add_argument("--columns", type=int, default=24)
    generate.add_argument("--known", choices=("model", "fitted"), default="model")
    generate.add_argument(
        "--motion", action="store_true", help="Also apply the Phase 1.4 simulations"
    )
    generate.add_argument("--size", type=float, default=8.0)
    showcase = commands.add_parser(
        "showcase", help="Write all Jōyō glyphs and the locked example sheets"
    )
    profile = commands.add_parser(
        "adapt", help="Create a writer embedding from ordered measured XY samples"
    )
    profile.add_argument("--samples", type=Path, required=True)
    for command in (generate, showcase, profile):
        command.add_argument("--model", type=Path)
        command.add_argument("--method", choices=METHODS)
        command.add_argument("--out", type=Path, required=command is not showcase)
    generate.add_argument("--style", choices=("faithful", "letter"), default="letter")
    generate.add_argument("--profile", type=Path)


def dispatch_phase2(args):
    from .data import prepare, safe_output, settings

    plan = settings(args.settings, args.results)
    if args.kanji_action == "prepare":
        return prepare(plan)
    if args.kanji_action == "benchmark":
        from .benchmark import benchmark

        return benchmark(plan)
    from .output import Generator, export_text, observed_profile, showcase

    path = safe_output(args.out or plan.output / "showcase")
    if args.kanji_action == "showcase":
        return showcase(Generator(plan, args.model, args.method), path)
    if args.kanji_action == "adapt":
        model = args.model or plan.output / "models" / "shared.json.gz"
        return observed_profile(Generator(plan, model, args.method), args.samples, path)
    if not 2.5 <= args.size <= 25:
        raise ValueError("Physical writing cell must be 2.5–25 mm")
    if args.profile and args.known == "fitted":
        raise ValueError("Fitted mode requires the original training writer")
    text = (
        args.text
        if args.text is not None
        else args.text_file.read_text(encoding="utf-8")
    )
    generator = Generator(
        plan,
        args.model,
        args.method,
        args.style,
        args.profile,
        use_fitted=args.known == "fitted",
    )
    return export_text(
        generator,
        text,
        path,
        plan.seed if args.seed is None else args.seed,
        args.variants,
        args.strength,
        args.columns,
        motion=args.motion,
        em=args.size,
    )
