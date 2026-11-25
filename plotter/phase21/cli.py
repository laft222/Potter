"""Opt-in Phase 2.1 handwriting variation commands."""

from dataclasses import fields, replace
from pathlib import Path

from .model import Controls


def add_phase21(parsers):
    p = parsers.add_parser(
        "phase21", help="Compare and control hierarchical handwriting variation"
    )
    p.add_argument("--settings", type=Path, default=Path("phase21.toml"))
    p.add_argument("--results", type=Path)
    sub = p.add_subparsers(dest="variation_action", required=True)
    bench = sub.add_parser("benchmark")
    bench.add_argument(
        "--section",
        choices=("all", "letters", "repetition", "controls", "writers"),
        default="all",
    )
    gen = sub.add_parser("generate")
    group = gen.add_mutually_exclusive_group(required=True)
    group.add_argument("--text")
    group.add_argument("--text-file", type=Path)
    gen.add_argument(
        "--preset",
        choices=("legacy", "precise", "natural", "relaxed", "expressive", "faithful"),
        default="natural",
    )
    gen.add_argument("--seed", type=int)
    gen.add_argument("--variant", type=int, default=1)
    gen.add_argument("--columns", type=int, default=24)
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--model", type=Path)
    gen.add_argument("--profile", type=Path)
    gen.add_argument(
        "--method",
        choices=(
            "glyph",
            "stroke_stats",
            "stroke_rbf",
            "component",
            "hierarchical",
            "mlp",
            "gnn",
        ),
    )
    gen.add_argument("--motion", action="store_true")
    for f in fields(Controls):
        gen.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=float)


def dispatch_phase21(args):
    from ..phase2.data import safe_output
    from ..phase2.output import Generator
    from .experiment import benchmark, export, load
    from .model import VariationEngine

    plan, output, seed, presets = load(args.settings, args.results)
    if args.variation_action == "benchmark":
        if args.section in ("all", "writers"):
            from .writers import compare_writers

            if args.section == "all":
                benchmark(plan, output, seed, presets, section="all")
            return compare_writers(plan, output, seed)
        return benchmark(plan, output, seed, presets, section=args.section)
    seed = args.seed if args.seed is not None else seed
    text = (
        args.text
        if args.text is not None
        else args.text_file.read_text(encoding="utf-8")
    )
    if not (
        0 <= seed
        and 0 <= args.variant <= 10000
        and 1 <= args.columns <= 60
        and len(text) <= 220
    ):
        raise ValueError("Invalid seed, variant, text length or line width")
    selected = {
        f.name: getattr(args, f.name)
        for f in fields(Controls)
        if getattr(args, f.name) is not None
    }
    if args.preset == "legacy" and set(selected) - {"variation"}:
        raise ValueError("The legacy preset only supports variation strength")
    controls = replace(presets[args.preset], **selected)
    engine = VariationEngine(
        Generator(plan, args.model, args.method, profile=args.profile),
        controls,
        args.preset == "legacy",
    )
    return export(
        engine,
        text,
        seed,
        args.variant,
        args.columns,
        safe_output(args.out),
        moving=args.motion,
    )
