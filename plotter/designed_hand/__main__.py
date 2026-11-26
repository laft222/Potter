"""Generate deterministic written Japanese in an authored pen style."""

import argparse
from pathlib import Path

from ..data import Reference
from ..natural_hand.render import png, raster
from ..observed_hand.study import vector
from .model import MODE, Hand
from .page import document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("data/kanjivg.zip"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=MODE, default="learned")
    parser.add_argument(
        "--policy", choices=("context", "separate", "running"), default="context"
    )
    parser.add_argument(
        "--direction", choices=("horizontal", "vertical"), default="horizontal"
    )
    parser.add_argument(
        "--links",
        action="store_true",
        help="Permit thin pen-down bridges between eligible kana",
    )
    args = parser.parse_args()
    text = (
        args.text
        if args.text is not None
        else args.text_file.read_text(encoding="utf-8")
    )
    with Reference(args.reference) as reference:
        page = document(
            Hand(reference),
            text,
            mode=args.method,
            policy=args.policy,
            direction=args.direction,
            links=args.links,
        )
    out = args.output
    png(raster(page, 0.84), out.parent / f"{out.name}.png")
    vector(out.parent, out.name, page)


if __name__ == "__main__":
    main()
