"""Generate one stable handwritten style with optional observed variation."""

import argparse
from pathlib import Path

from ..data import Reference, read_json
from ..natural_hand.assets import acquire as acquire_fonts
from ..natural_hand.generate import Writer
from ..natural_hand.render import png, raster
from ..observed_hand.composition import place_in_cells
from ..observed_hand.study import vector
from .style import STAGES, Book, source_frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    text = p.add_mutually_exclusive_group(required=True)
    text.add_argument("--text")
    text.add_argument("--text-file", type=Path)
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--variation", type=float, default=0.0)
    p.add_argument("--effort", type=float)
    p.add_argument("--seed", type=int, default=1540)
    p.add_argument(
        "--direction", choices=("horizontal", "vertical"), default="horizontal"
    )
    p.add_argument("--layout", choices=("optical", "cells"), default="optical")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root = Path.cwd()
    release = root / "docs/mature-hand-results/settings.json"
    if a.effort is None and not release.is_file():
        p.error("Pass --effort or use the published settings.json")
    effort = a.effort if a.effort is not None else read_json(release)["effort"]
    stage = a.stage or ("varied" if a.variation else "mature")
    script = a.text if a.text is not None else a.text_file.read_text(encoding="utf-8")
    records, video = source_frames(root)
    with Reference(root / "data/kanjivg.zip") as ref:
        doc = Book(ref, records, video).make(
            script,
            stage=stage,
            variation=a.variation,
            effort=effort,
            seed=a.seed,
            direction=a.direction,
        )
        if a.layout == "cells":
            assets = root / "runs/natural-hand/assets"
            acquire_fonts(assets)
            writer = Writer(
                ref, assets, read_json(root / "docs/natural-hand-results/model.json")
            )
            cells = writer.make(script, method="font", direction=a.direction, amount=0)
            place_in_cells(doc, cells, preserve_extent=True)
    png(raster(doc, 0.85), a.output.with_suffix(".png"))
    vector(a.output.parent, a.output.name, doc)


if __name__ == "__main__":
    main()
