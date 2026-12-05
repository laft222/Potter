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
    parser.add_argument("--hardware-lab", action="store_true", help="enable local-only H1.2 verification")
    parser.add_argument("--printer-ip", help="optional, explicit private IPv4 for the H1.2 lab")
    args = parser.parse_args()
    if args.printer_ip and not args.hardware_lab:
        parser.error("--printer-ip requires --hardware-lab")
    if args.hardware_lab and args.host not in {"localhost", "127.0.0.1"}:
        parser.error("--hardware-lab is limited to localhost")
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
        hardware = None
        if args.hardware_lab:
            from ..phaseh12.control import Lab
            from ..phaseh12.transport import lan_ip

            hardware = Lab(lan_ip(args.printer_ip) if args.printer_ip else None)
        service = Service(args.config, reference=reference, hardware=hardware)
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
