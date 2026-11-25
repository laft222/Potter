"""CLI for the recognition experiment and its pinned language assets."""

from pathlib import Path


def add_phase32(sub):
    command = sub.add_parser("phase32", help="原稿認識・文字枠・教師品質を比較")
    command.add_argument("--config", type=Path, default=Path("phase32.toml"))
    command.add_argument("--out", type=Path)
    actions = command.add_subparsers(dest="action", required=True)
    actions.add_parser("fetch-bert", help="日本語BERTの固定資産を取得・照合")
    actions.add_parser("evaluate", help="認識・領域・固定教師の比較結果を作成")


def dispatch_phase32(args):
    from .source import Study

    study = Study(args.config, output=args.out)
    if args.action == "fetch-bert":
        from .language import fetch_bert

        fetch_bert(study.out)
    else:
        from .evaluate import evaluate

        evaluate(study)
