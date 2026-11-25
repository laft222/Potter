"""Opaque, black SVGs directly from exported Bézier coordinates."""

import json
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ..export import path_data, svg_root, xml


def paths(doc):
    for glyph in doc["glyphs"]:
        for stroke in glyph["strokes"]:
            yield glyph, stroke, stroke["curve_parameters"]["segments"]


def pure_svg(doc):
    width, height = doc["coordinate_system"]["size"]
    root = svg_root(width, height)
    info = xml("metadata")
    info.text = json.dumps(
        {
            k: doc[k]
            for k in (
                "source",
                "model_sha256",
                "kana_model_sha256",
                "seed",
                "variant",
                "strength",
                "phase22",
                "phase24",
                "phase25",
                "phase26",
                "phase27",
                "phase28",
                "phase29",
            )
            if k in doc
        },
        ensure_ascii=False,
    )
    root.append(info)
    root.append(
        xml("rect", x="0", y="0", width=str(width), height=str(height), fill="#ffffff")
    )
    for glyph, stroke, curve in paths(doc):
        root.append(
            xml(
                "path",
                d=path_data(np.asarray(curve)),
                fill="none",
                stroke="#000000",
                **{
                    "stroke-width": "3.2",
                    "stroke-linecap": "round",
                    "stroke-linejoin": "round",
                    "data-glyph-index": str(glyph["glyph_index"]),
                    "data-stroke-id": stroke["stroke_id"],
                },
            )
        )
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def rasterize_svg(source: Path, target: Path, *, dpi=192):
    subprocess.run(
        [
            "inkscape",
            str(source),
            "--export-type=png",
            f"--export-filename={target}",
            f"--export-dpi={dpi}",
        ],
        check=True,
        capture_output=True,
    )
