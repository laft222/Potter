"""Phase 3.1 command entry point, independent of generation."""

from pathlib import Path


def add_phase31(sub):
    command = sub.add_parser("phase31", help="教師ストローク抽出を原稿から監査")
    command.add_argument("--config", type=Path, default=Path("phase31.toml"))
    command.add_argument("--out", type=Path)
    subcommands = command.add_subparsers(dest="action", required=True)
    subcommands.add_parser(
        "audit", help="比較画像、座標、誤差データとGUI用データを生成"
    )


def dispatch_phase31(args):
    from .corpus import Study
    from .evaluate import evaluate

    evaluate(Study(args.config, output=args.out))
