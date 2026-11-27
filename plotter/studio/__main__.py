"""Start Plotter Studio using only the pinned KanjiVG reference and Python dependencies."""

import argparse
import tomllib
from pathlib import Path

from ..data import fetch
from .server import serve
from .service import Service


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("serve", "prepare"), nargs="?", default="serve"
    )
    parser.add_argument("--config", type=Path, default=Path("phase50.toml"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--ocr", action="store_true", help="prepare: fetch pinned Japanese OCR models"
    )
    parser.add_argument("--port", type=int)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    with args.config.open("rb") as f:
        settings = tomllib.load(f)["studio"]
    reference = args.reference or args.config.resolve().parent / settings["reference"]
    if args.action == "prepare":
        fetch(reference)
        if args.ocr:
            from .ocr import prepare

            prepare(args.config.resolve().parent / settings["ocr_models"])
        print(reference.resolve())
        return
    try:
        service = Service(args.config, reference=reference)
    except ValueError as exc:
        parser.exit(2, f"{exc}\npython -m plotter.studio prepare\n")
    try:
        serve(
            service,
            args.host,
            args.port if args.port is not None else settings["default_port"],
        )
    finally:
        service.close()


if __name__ == "__main__":
    main()
