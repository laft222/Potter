"""Generate Japanese text from ordered recorded samples and optional learned movements."""

import argparse
from pathlib import Path

from ..data import Reference, atomic_bytes, read_json, write_json
from ..natural_hand.assets import acquire as acquire_fonts
from ..natural_hand.generate import Writer
from ..natural_hand.render import png, raster, svg
from .corpus import WRITERS, acquire, load
from .engine import METHODS, Engine
from .preference import AXES, select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text")
    inputs.add_argument("--text-file", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--style", default="native", choices=WRITERS)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--method", choices=METHODS)
    choice.add_argument("--preference-ranking", type=Path)
    parser.add_argument("--preference-axis", choices=AXES, default="naturalness")
    parser.add_argument(
        "--direction", default="horizontal", choices=("horizontal", "vertical")
    )
    parser.add_argument("--seed", type=int, default=3737)
    parser.add_argument(
        "--model", type=Path, default=Path("runs/observed-hand/direct.pt")
    )
    args = parser.parse_args()
    source = Path("runs/observed-hand/sources")
    acquire(source)
    records = load(source, Path("docs/observed-hand-results/strokelod-xy.json"))
    method = (
        select(read_json(args.preference_ranking), args.preference_axis)
        if args.preference_ranking
        else args.method or "hybrid"
    )
    model = None
    if method == "direct":
        from .direct import load as open_model

        model = open_model(args.model)
    text = (
        args.text
        if args.text is not None
        else args.text_file.read_text(encoding="utf-8")
    )
    with Reference(Path("data/kanjivg.zip")) as ref:
        fallback = None
        if method == "guarded":
            assets = Path("runs/natural-hand/assets")
            acquire_fonts(assets)
            fallback = Writer(
                ref, assets, read_json("docs/natural-hand-results/model.json")
            )
        doc = Engine(records, ref, model, fallback).document(
            text, args.style, method, args.direction, args.seed
        )
    png(raster(doc, 0.83), args.output.with_suffix(".png"))
    write_json(args.output.with_suffix(".json"), doc)
    atomic_bytes(args.output.with_suffix(".svg"), svg(doc).encode())
    atomic_bytes(
        args.output.with_name(args.output.stem + "-center.svg"),
        svg(doc, centerlines=True).encode(),
    )


if __name__ == "__main__":
    main()
