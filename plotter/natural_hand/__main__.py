"""Write a Japanese document as ordered JSON, editable centerlines and rendered ink."""

import argparse
from pathlib import Path

from ..data import Reference, atomic_bytes, read_json, write_json
from ..rhythm.layout import compose
from ..rhythm.model import MODELS
from .assets import acquire
from .generate import METHODS, STYLES, Writer
from .render import png, raster, svg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    text = parser.add_mutually_exclusive_group(required=True)
    text.add_argument("--text")
    text.add_argument("--text-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--style", choices=STYLES, default="clear")
    parser.add_argument("--method", choices=METHODS, default="hierarchy")
    parser.add_argument("--seed", type=int, default=3607)
    parser.add_argument(
        "--direction", choices=["vertical", "horizontal"], default="horizontal"
    )
    parser.add_argument("--variation", type=float, default=1.0)
    parser.add_argument(
        "--rhythm",
        choices=("balanced", "full"),
        help="Apply a learned paragraph layout",
    )
    parser.add_argument(
        "--rhythm-model",
        type=Path,
        default=Path("docs/paragraph-rhythm-results/rhythm-model.json"),
    )
    parser.add_argument("--rhythm-process", choices=MODELS)
    parser.add_argument("--rotation", type=float, default=1.0)
    parser.add_argument("--shear", type=float, default=1.0)
    parser.add_argument("--local", type=float, default=1.0)

    args = parser.parse_args()
    root = Path("runs/natural-hand")
    assets = root / "assets"
    acquire(assets)
    model_path = args.model or root / "model.json"
    if args.model is None and not model_path.is_file():
        model_path = Path("docs/natural-hand-results/model.json")
    if not model_path.is_file():
        parser.error(
            "Run python -m plotter.natural_hand.experiment --quick to fit the local model"
        )
    content = (
        args.text
        if args.text is not None
        else args.text_file.read_text(encoding="utf-8")
    )
    with Reference(Path("data/kanjivg.zip")) as ref:
        writer = Writer(
            ref,
            assets,
            read_json(model_path),
            read_json("docs/teacher-retraining-results/generation-profile.json")
            if args.method == "prior"
            else None,
        )
        doc = writer.make(
            content, args.style, args.method, args.direction, args.seed, args.variation
        )
    if args.rhythm:
        doc = compose(
            doc,
            read_json(args.rhythm_model),
            args.rhythm,
            mode=args.rhythm_process,
            amount=args.variation,
            rotation=args.rotation,
            shear=args.shear,
            local=args.local,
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
