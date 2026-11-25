"""Phase 3.0 analysis entry point."""

from pathlib import Path


def add_phase30(sub):
    command = sub.add_parser("phase30", help="筆記者固有の特徴を工程別に測定")
    command.add_argument("--config", type=Path, default=Path("phase30.toml"))
    actions = command.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("prepare", help="固定原稿から評価領域を再構成")
    prepare.add_argument("--workers", type=int, default=3)
    actions.add_parser("evaluate", help="診断、比較、GUI用の成果物を出力")


def dispatch_phase30(args):
    from .corpus import Study

    study = Study(args.config)
    if args.action == "prepare":
        from .corpus import prepare

        if not 1 <= args.workers <= 8:
            raise ValueError("Set workers to 1–8")
        prepare(study, args.workers)
    else:
        from .evaluate import evaluate

        evaluate(study)
