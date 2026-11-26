"""Render Phase 3.12 Japanese handwriting or its evaluation gallery."""

import argparse
from dataclasses import replace
from pathlib import Path

from ..data import Reference
from ..natural_hand.render import png, raster
from ..observed_hand.study import vector
from .glyphs import STYLES, Hand
from .page import configuration, document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("phase312.toml"))
    samples = parser.add_mutually_exclusive_group(required=True)
    samples.add_argument("--text")
    samples.add_argument("--text-file", type=Path)
    samples.add_argument("--study", action="store_true")
    parser.add_argument("--style", choices=STYLES)
    parser.add_argument("--parser", choices=("ginza", "off"))
    parser.add_argument(
        "--direction", choices=("horizontal", "vertical"), default="horizontal"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ocr", action="store_true")
    parser.add_argument("--ndl", action="store_true")
    parser.add_argument("--historical-image", type=Path)
    args = parser.parse_args()
    shaping, layout, preset, default_out = configuration(args.config)
    if args.parser:
        layout = replace(layout, parser=args.parser)
    out = args.output or default_out / "example"
    with Reference("data/kanjivg.zip") as reference:
        if args.study:
            from .study import study

            study(
                reference,
                shaping,
                layout,
                args.output or default_out,
                args.ocr,
                args.ndl,
                args.historical_image,
            )
            return
        text = (
            args.text
            if args.text is not None
            else args.text_file.read_text(encoding="utf-8")
        )
        page = document(
            Hand(reference, args.style or preset, shaping),
            text,
            layout,
            direction=args.direction,
        )
    png(raster(page, 0.84), out.parent / (out.name + ".png"))
    png(raster(page, 0.84, centerlines=True), out.parent / (out.name + "-center.png"))
    vector(out.parent, out.name, page)


if __name__ == "__main__":
    main()
