"""Measure the effect of separately reconstructing kana voicing marks."""

import numpy as np

from ..phase2.data import estimate
from ..phase12.curves import warp_glyph
from .evaluate import structure


def compare_marks(writer):
    result = []
    for style in ("clear", "round", "brisk"):
        for char in "でがパびポ":
            font = writer.fonts[style]
            glyph = writer.glyph(char)
            mask, clipped = font.mask(char, 144)
            if clipped:
                continue
            fit = estimate(glyph, mask)
            old = warp_glyph(glyph, fit["global"], fit["local"])
            new, *_ = writer.base(char, style, True)
            for method, paths in (("joint_registration", old), ("separate_marks", new)):
                data = {
                    "glyphs": [
                        {
                            "character": char,
                            "line": 1,
                            "source": font.config.writer_id,
                            "strokes": [
                                {"cubics": np.asarray(c).tolist()} for c in paths
                            ],
                        }
                    ]
                }
                result.append(
                    {
                        "style": style,
                        "character": char,
                        "method": method,
                        "clearance": structure(data)["minimum_kana_mark_clearance"],
                    }
                )
    return result
