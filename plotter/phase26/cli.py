"""Train, inspect and export the optional writing exhibit."""

from pathlib import Path

from ..data import read_json, write_json
from ..phase23.gallery import export
from ..phase24.cli import name_to_file
from .corpus import DEFAULT, Study, prepare
from .experiment import evaluate
from .external import fetch, measure
from .service import Exhibition
from .training import train


def add_phase26(commands):
    p = commands.add_parser("phase26", help="改善ストロークと筆跡展示")
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path)
    sub = p.add_subparsers(dest="action", required=True)
    setup = sub.add_parser("prepare")
    setup.add_argument("--workers", type=int, default=3)
    sub.add_parser("train")
    sub.add_parser("external")
    compare = sub.add_parser("evaluate")
    compare.add_argument("--full", action="store_true")
    gen = sub.add_parser("generate")
    gen.add_argument("text")
    gen.add_argument("--mode", choices=("legacy", "refined"), default="refined")
    gen.add_argument("--preset", default="letter")
    gen.add_argument(
        "--direction", choices=("horizontal", "vertical"), default="horizontal"
    )
    gen.add_argument("--seed", type=int)
    gen.add_argument("--recipe", type=Path)
    gen.add_argument("--variation", type=float, default=0.35)
    gen.add_argument("--name", default="sample")


def dispatch_phase26(args):
    s = Study(args.config, args.out)
    if args.action == "prepare":
        if not 1 <= args.workers <= 12:
            raise ValueError("Set workers to 1–12")
        prepare(s, args.workers)
    elif args.action == "external":
        fetch(s)
        measure(s)
    elif args.action == "train":
        train(s)
    elif args.action == "evaluate":
        evaluate(s, full=args.full)
    else:
        exhibit = Exhibition(s.studio, s.output, s.phase25, s.phase24)
        request = {k: getattr(args, k) for k in ("text", "direction", "variation")}
        request["seed"] = s.spec["seed"] if args.seed is None else args.seed
        if args.recipe:
            data = read_json(args.recipe)
            request["recipe"] = data.get("recipe", data)
        document, seconds = exhibit.render(
            request, mode=args.mode, preset=args.preset, details=True
        )
        name = name_to_file(args.name)
        export(s.output / "generated", name, document)
        write_json(
            s.output / "generated" / f"{name}-run.json",
            {
                "seconds": seconds,
                "mode": args.mode,
                "preset": args.preset,
                "request": request,
            },
        )
