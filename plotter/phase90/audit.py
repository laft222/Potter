"""Audit base provenance, retained roles, and topology across the Joyo list."""

import argparse
import csv
import string
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np

from ..phase70.audit import geometry
from ..phase80.study import csv_write, json_write
from ..studio.service import Service
from .glyphs import curve_set


def noop(*_):
    pass


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("phase90.toml"))
    cli.add_argument("--out", type=Path, default=Path("runs/phase9.0"))
    cli.add_argument(
        "--supplement-only",
        action="store_true",
        help="Refresh the symbol and alphabet rows of an existing audit",
    )
    opts = cli.parse_args()
    spec = tomllib.loads(opts.config.read_text())["study"]
    root = opts.config.resolve().parent
    joyo = "".join((root / "docs/phase7.0-results/joyo.txt").read_text().split())
    if len(set(joyo)) != 2136:
        raise ValueError("Unexpected Joyo count")
    alphabet = (
        "".join(chr(i) for i in range(0x3041, 0x3097))
        + "".join(chr(i) for i in range(0x30A1, 0x30FB))
        + string.ascii_letters
        + string.digits
        + "、。！？・「」ー（）［］＋－％"
    )
    text = joyo + alphabet
    opts.out.mkdir(parents=True, exist_ok=True)
    service = Service(root / spec["studio"])
    try:
        data = []
        start_index = 0
        if opts.supplement_only:
            with (opts.out / "repertoire.csv").open() as file:
                data = [r for r in csv.DictReader(file) if r["group"] == "joyo"]
            if [r["character"] for r in data] != list(joyo):
                raise ValueError("Run the full Joyo audit first")
            for row in data:
                for key in (
                    "base_strokes",
                    "result_strokes",
                    "accepted_parts",
                    "guarded_parts",
                    "lost_contacts",
                    "added_contacts",
                ):
                    row[key] = int(row[key] or 0)
                row["geometry_changed"] = row["geometry_changed"] == "True"
            start_index = len(joyo) // 64 * 64
        neutral = {"shape_mode": "fixed", "parser": "off", "variation": 0}
        for start in range(start_index, len(text), 64):
            chunk = text[start : start + 64]
            variants = []
            for engine in ("phase81", "phase90"):
                settings = service.normalize(
                    {"settings": neutral | {"glyph_engine": engine}}
                )["settings"]
                variants.append(
                    service.shapers[engine].shape_line(
                        chunk, settings, lambda *_: {}, start, noop
                    )
                )
            for a, g in zip(*variants, strict=True):
                if opts.supplement_only and g["index"] < len(joyo):
                    continue
                reference, result = map(curve_set, (a, g))
                changes = g["source_study"].get("component_space", [])
                signals = geometry(result, reference) if result and reference else {}
                data.append(
                    {
                        "character": g["character"],
                        "group": "joyo" if g["index"] < len(joyo) else "supplement",
                        "base": a["source"],
                        "result": g["source"],
                        "base_strokes": len(reference),
                        "result_strokes": len(result),
                        "accepted_parts": sum(v["accepted"] for v in changes),
                        "guarded_parts": sum(not v["accepted"] for v in changes),
                        "geometry_changed": len(reference) != len(result)
                        or any(
                            not np.array_equal(u, v)
                            for u, v in zip(reference, result, strict=True)
                        ),
                        **signals,
                    }
                )
        csv_write(opts.out / "repertoire.csv", data)
        result = {}
        for group in ("joyo", "supplement"):
            subset = [r for r in data if r["group"] == group]
            result[group] = {
                "characters": len(subset),
                "provenance": dict(Counter(r["base"] for r in subset)),
                "with_space_update": sum(
                    bool(r["accepted_parts"]) and r["geometry_changed"] for r in subset
                ),
                "accepted_parts": sum(r["accepted_parts"] for r in subset),
                "guarded_parts": sum(r["guarded_parts"] for r in subset),
                "any_contact_change": sum(
                    bool(r.get("lost_contacts") or r.get("added_contacts"))
                    for r in subset
                ),
                "unsupported": sum(not r["result_strokes"] for r in subset),
            }
        json_write(opts.out / "repertoire-summary.json", result)
    finally:
        service.close()


if __name__ == "__main__":
    main()
