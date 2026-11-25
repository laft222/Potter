from pathlib import Path


def add_phase33(sub):
    cmd = sub.add_parser("phase33", help="原寸骨格による教師ストロークを比較")
    cmd.add_argument("--config", default=Path("phase33.toml"), type=Path)
    actions = cmd.add_subparsers(dest="action", required=True)
    experiment = actions.add_parser("evaluate")
    experiment.add_argument("--workers", type=int, default=1)
