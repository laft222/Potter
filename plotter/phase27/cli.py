"""Phase 2.7 data preparation, experiments, and comparable stroke exports."""

from pathlib import Path

from ..phase23.cli import fetch_sdt
from ..phase23.gallery import export
from ..phase24.cli import name_to_file
from .corpus import DEFAULT, Study, collect
from .experiment import run
from .service import METHODS, Workshop
from .training import train


def add_phase27(commands):
    command = commands.add_parser("phase27", help="実原稿と手書き生成方式の比較")
    command.add_argument("--config", type=Path, default=DEFAULT)
    command.add_argument("--out", type=Path)
    actions = command.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("prepare")
    prep.add_argument("--workers", type=int, default=3)
    actions.add_parser("train")
    actions.add_parser("fetch-sdt")
    actions.add_parser("evaluate")
    gen = actions.add_parser("generate")
    gen.add_argument("text")
    gen.add_argument("--method", choices=METHODS, default="auto")
    gen.add_argument("--scope", choices=("seen", "strict", "tablet"), default="seen")
    gen.add_argument(
        "--direction", choices=("horizontal", "vertical"), default="horizontal"
    )
    gen.add_argument("--variation", type=float, default=0.0)
    gen.add_argument("--guard", action="store_true")
    gen.add_argument("--grid", action="store_true")
    gen.add_argument("--seed", type=int)
    gen.add_argument("--name", default="sample")


def dispatch_phase27(args):
    study = Study(args.config, args.out)
    if args.action == "prepare":
        if not 1 <= args.workers <= 12:
            raise ValueError("Choose 1–12 workers")
        collect(study, args.workers)
    elif args.action == "train":
        train(study)
    elif args.action == "fetch-sdt":
        fetch_sdt(study.output / "dependencies" / "sdt")
    elif args.action == "evaluate":
        run(study)
    else:
        payload = {
            k: getattr(args, k)
            for k in ("text", "method", "scope", "direction", "variation", "guard")
        }
        payload["seed"] = study.spec["seed"] if args.seed is None else args.seed
        payload["layout"] = not args.grid
        doc = Workshop(study).render(payload)
        export(study.output / "generated", name_to_file(args.name), doc)
