"""Reproducible Phase 2.8 commands with lazy model imports."""

from pathlib import Path

from . import METHODS


def add_phase28(commands):
    parser = commands.add_parser("phase28", help="再帰的に漢字部品を学習・比較")
    parser.add_argument("--config", type=Path, default=Path("phase28.toml"))
    parser.add_argument("--out", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("prepare")
    prepare.add_argument("--workers", type=int, default=2)
    for command in ("train", "evaluate", "audit", "gallery"):
        actions.add_parser(command)
    generate = actions.add_parser("generate")
    generate.add_argument("text")
    generate.add_argument("--method", choices=METHODS, default="auto")
    generate.add_argument(
        "--direction", choices=("horizontal", "vertical"), default="horizontal"
    )
    generate.add_argument("--variation", type=float, default=0.0)
    generate.add_argument("--writer")
    generate.add_argument("--name", default="sample")
    generate.add_argument("--motion", action="store_true")
    inspect = actions.add_parser("inspect")
    inspect.add_argument("character")
    inspect.add_argument("--method", choices=METHODS, default="d")


def dispatch_phase28(args):
    from .corpus import Study

    study = Study(args.config, args.out)
    if args.action == "prepare":
        from .corpus import collect

        if not 1 <= args.workers <= 8:
            raise ValueError("Set workers to 1–8")
        collect(study, args.workers)
    elif args.action == "train":
        from .model import train

        train(study)
    elif args.action in {"evaluate", "audit"}:
        from .evaluate import audit, run

        (audit if args.action == "audit" else run)(study)
    elif args.action == "gallery":
        from .gallery import build

        build(study)
    else:
        from ..data import write_json
        from ..phase23.gallery import export
        from ..phase24.cli import name_to_file
        from .service import Documents

        doc = Documents(study)
        if args.action == "inspect":
            out = doc.inspect(args.character, args.method)
            write_json(study.out / "generated" / "component-trace.json", out)
        else:
            request = {
                k: getattr(args, k)
                for k in ("text", "method", "direction", "variation", "writer")
            }
            result = doc.render(request)
            path = study.out / "generated"
            name = name_to_file(args.name)
            export(path, name, result)
            if args.motion:
                if len(result["glyphs"]) > 75:
                    raise ValueError("Simulate at most 75 glyphs")
                write_json(
                    path / f"{name}-motion.json",
                    study.studio.motion(result, doc.gen, ("gesture", "a1")),
                )
