"""CLI for letter-quality kana stroke generation."""
from pathlib import Path

from .letter import DEFAULT_STRENGTH
from .render import STYLES
from .selection import METHODS


def add_phase13(parsers):
    parser = parsers.add_parser("phase13", help="Build and generate kana for letters")
    parser.add_argument("--settings", type=Path, default=Path("phase13.toml"))
    parser.add_argument("--results", type=Path)
    commands = parser.add_subparsers(dest="letter_action", required=True)
    commands.add_parser("build", help="Build the letter models and compare sources and methods")
    generate = commands.add_parser("generate", help="Generate ordered kana in SVG, JSON and PNG")
    text = generate.add_mutually_exclusive_group(required=True)
    text.add_argument("--text")
    text.add_argument("--text-file", type=Path)
    generate.add_argument("--variants", type=int, default=4)
    generate.add_argument("--columns", type=int, default=24)
    generate.add_argument("--strength", type=float, default=DEFAULT_STRENGTH)
    generate.add_argument("--method", choices=METHODS, default="chosen")
    generate.add_argument("--ink", choices=STYLES, default="uniform")
    visuals = commands.add_parser("showcase", help="Write the full kana chart, letters, and variant comparisons")
    for sub in (generate, visuals):
        sub.add_argument("--model", type=Path)
        sub.add_argument("--seed", type=int)
        sub.add_argument("--out", type=Path, required=sub is generate)


def dispatch_phase13(args):
    from ..data import Reference
    from ..phase12.data import kana_glyphs
    from .build import build, read_settings, safe_output
    from .letter import export_letter, read_model

    settings = read_settings(args.settings, args.results)
    if args.letter_action == "build":
        return build(settings)
    store = args.model or settings.output / "models" / f"{settings.default}.json"
    with Reference(settings.previous.base.reference) as reference:
        if reference.source != read_model(store)["source"]:
            raise ValueError("KanjiVG differs from the Phase 1.3 model")
        glyphs = kana_glyphs(reference)
    seed = settings.seed if args.seed is None else args.seed
    if args.letter_action == "generate":
        content = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
        return export_letter(store, glyphs, content, safe_output(args.out), seed=seed, variants=args.variants,
                             strength=args.strength, columns=args.columns, ink=args.ink, method=args.method)
    from .visuals import showcase

    if seed < 0:
        raise ValueError("Use a nonnegative seed")
    return showcase(safe_output(args.out or settings.output / "showcase"), store, glyphs, seed)
