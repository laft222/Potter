"""Write Phase 4.0 time series, render them with different pens, or run the study."""

import argparse
import tomllib
from dataclasses import replace
from pathlib import Path

from ..data import Reference, read_json
from ..phase312.glyphs import STYLES, Hand
from ..phase312.page import configuration, document
from .export import save
from .ink import MODES, PENS, film
from .motion import Settings, motion

CALIBRATION = Path("docs/phase4.0-results/calibration.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_mutually_exclusive_group(required=True)
    a.add_argument("--text")
    a.add_argument("--text-file", type=Path)
    a.add_argument("--page-json", type=Path)
    a.add_argument("--motion-json", type=Path)
    a.add_argument("--study", action="store_true")
    p.add_argument("--config", type=Path, default=Path("phase40.toml"))
    p.add_argument("--output", type=Path)
    p.add_argument("--style", choices=STYLES)
    p.add_argument(
        "--direction", choices=("horizontal", "vertical"), default="horizontal"
    )
    p.add_argument("--parser", choices=("ginza", "off"))
    p.add_argument("--pen", choices=PENS)
    p.add_argument("--model", choices=MODES)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--ocr", action="store_true")
    p.add_argument("--ndl", action="store_true")
    opts = p.parse_args()
    with opts.config.open("rb") as file:
        cfg = tomllib.load(file)
    settings = Settings(**cfg["motion"])
    drawing = cfg["render"]
    model = opts.model or drawing["model"]
    out = Path(cfg["experiment"]["output"])
    if opts.study:
        from .study import study

        study(opts.output or out, settings, drawing, opts.ocr, opts.ndl)
        return
    fit = None
    if model == "F" or (model == "G" and not opts.motion_json):
        path = opts.calibration or CALIBRATION
        if not path.is_file():
            p.error(
                "F and G use the published calibration; pass --calibration or run --study"
            )
        fit = read_json(path)
    page = None
    if opts.motion_json:
        track = read_json(opts.motion_json)
        if track.get("schema") != "potter-writing-motion/1":
            p.error("The input is not a Phase 4.0 motion stream")
    else:
        if opts.page_json:
            page = read_json(opts.page_json)
        else:
            glyphs, layout, style, _ = configuration("phase312.toml")
            if opts.parser:
                layout = replace(layout, parser=opts.parser)
            text = (
                opts.text
                if opts.text is not None
                else opts.text_file.read_text(encoding="utf-8")
            )
            with Reference("data/kanjivg.zip") as ref:
                page = document(
                    Hand(ref, opts.style or style, glyphs),
                    text,
                    layout,
                    direction=opts.direction,
                )
        track = motion(page, settings, fit if model in {"F", "G"} else None)
    deposit = film(
        track,
        opts.pen or drawing["tool"],
        model,
        absorption=drawing["paper_absorption"],
        calibration=fit,
    )
    target = opts.output or out / "example"
    save(target.parent, page, track, deposit, scale=drawing["scale"], name=target.name)


if __name__ == "__main__":
    main()
