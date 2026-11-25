"""CLI for Phase 1.4 timed pen trajectories."""
from pathlib import Path


def add_phase14(parsers):
    parser = parsers.add_parser("phase14", help="Simulate kana handwriting and A1 mini motion limits")
    parser.add_argument("--settings", type=Path, default=Path("phase14.toml"))
    parser.add_argument("--results", type=Path)
    commands = parser.add_subparsers(dest="motion_action", required=True)
    demo = commands.add_parser("showcase", help="Generate the five ablations, figures, animation and full-kana timing")
    simulate = commands.add_parser("simulate", help="Generate the five ablations for supplied kana")
    text = simulate.add_mutually_exclusive_group(required=True)
    text.add_argument("--text")
    text.add_argument("--text-file", type=Path)
    simulate.add_argument("--size", type=float)
    simulate.add_argument("--out", type=Path, required=True)
    for command in (demo, simulate):
        command.add_argument("--model", type=Path, help="Override the Phase 1.3 letter checkpoint")


def dispatch_phase14(args):
    from ..data import Reference
    from ..phase12.data import kana_glyphs
    from ..phase13.letter import read_model
    from .config import load_settings, safe_output
    from .experiment import preview_experiment, scene_at, simulate_set
    from .pipeline import tuned_model

    settings = load_settings(args.settings, args.results)
    path = args.model or settings.source.output / "models" / f"{settings.source.default}.json"
    model = tuned_model(path, read_model(path))
    with Reference(settings.source.previous.base.reference) as reference:
        if model["source"] != reference.source:
            raise ValueError("Phase 1.3 checkpoint uses a different KanjiVG source")
        glyphs = kana_glyphs(reference)
    if args.motion_action == "showcase":
        return preview_experiment(settings.output, model, glyphs, settings)
    size = settings.default_size if args.size is None else args.size
    content = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
    if not 2.5 <= size <= 25 or len(content) > 150:
        raise ValueError("Use a 2.5–25 mm cell and text up to 150 characters")
    return simulate_set(safe_output(args.out), settings, scene_at(settings, model, glyphs, content, size))
