"""Phase 2.9 commands, with optional model dependencies loaded on demand."""

from pathlib import Path

from . import METHODS, POLICIES


def add_phase29(sub):
    command = sub.add_parser("phase29", help="筆記者固有の部品と相対空間配分を学習")
    command.add_argument("--config", type=Path, default=Path("phase29.toml"))
    command.add_argument("--out", type=Path)
    actions = command.add_subparsers(dest="action", required=True)
    collect = actions.add_parser("prepare")
    collect.add_argument("--workers", type=int, default=2)
    for name in ("train", "evaluate", "audit", "gallery"):
        actions.add_parser(name)
    for name in ("inspect", "generate"):
        parser = actions.add_parser(name)
        parser.add_argument("text")
        parser.add_argument(
            "--method", choices=METHODS, default="e" if name == "inspect" else "auto"
        )
        parser.add_argument("--writer")
        parser.add_argument("--policy", choices=POLICIES)
        parser.add_argument("--anchor", type=float)
        if name == "generate":
            parser.add_argument(
                "--direction", choices=("horizontal", "vertical"), default="horizontal"
            )
            parser.add_argument("--variation", type=float, default=0.0)
            parser.add_argument("--motion", action="store_true")
            parser.add_argument("--name", default="sample")


def dispatch_phase29(args):
    from .corpus import Study, prepare

    study = Study(args.config, args.out)
    if args.action == "prepare":
        if not 1 <= args.workers <= 8:
            raise ValueError("Set workers to 1–8")
        prepare(study, args.workers)
    elif args.action == "train":
        from .train import train

        train(study)
    else:
        from .inference import Documents

        engine = Documents(study)
        if args.action == "evaluate":
            from .evaluate import evaluate

            evaluate(study, engine)
        elif args.action == "audit":
            from .audit import audit

            audit(study, engine)
        elif args.action == "gallery":
            from .gallery import gallery

            gallery(study, engine)
        else:
            from ..data import write_json
            from ..phase23.gallery import export
            from ..phase24.cli import name_to_file

            directory = study.out / "generated"
            if args.action == "inspect":
                doc = engine.inspect(
                    args.text,
                    args.method,
                    args.writer,
                    {"anchor": args.anchor, "policy": args.policy},
                )
                write_json(directory / "inspection.json", doc)
            else:
                keys = (
                    "text",
                    "method",
                    "writer",
                    "policy",
                    "anchor",
                    "direction",
                    "variation",
                )
                doc = engine.render({k: getattr(args, k) for k in keys})
                name = name_to_file(args.name)
                if args.motion and len(doc["glyphs"]) > 75:
                    raise ValueError("Simulate at most 75 glyphs")
                export(directory, name, doc)
                if args.motion:
                    write_json(
                        directory / f"{name}-motion.json",
                        study.studio.motion(doc, engine.gen, ("gesture", "a1")),
                    )
