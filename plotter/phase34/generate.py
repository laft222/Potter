"""Generate pen-ordered cubics with the recorded experimental writer profiles."""

import argparse
from functools import lru_cache
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from ..data import atomic_bytes, read_json, write_json
from ..phase24.model import StyleEngine, family
from ..phase30.corpus import Catalog
from .lines import place
from .teacher import calibrate


def generate(
    profile, reference, writer, text, method="selected", direction="horizontal"
):
    if writer not in profile["profiles"]:
        raise ValueError(f"Available writers: {', '.join(sorted(profile['profiles']))}")
    lines = [line for line in text.splitlines() if line.strip()]
    chars = {c for c in text if not c.isspace()}
    if not chars:
        raise ValueError("Provide at least one character")
    catalog = Catalog(reference, sorted(chars))
    if catalog.model_hash != profile["reference_sha256"]:
        raise ValueError("Profile and template revisions differ")
    engine = StyleEngine(catalog)
    selected = method == "selected"
    mode = profile["base"] if selected else method
    if mode not in profile["profiles"][writer]:
        raise ValueError(f"{mode} is unavailable for writer {writer}")
    offsets = profile["aspect_offsets"][writer]
    gap = next(
        (g for w, d, g in profile["writer_gaps"] if w == writer and d == direction),
        0.11,
    )

    if profile["layout"] != "writer_gap":
        gap = 0.11

    @lru_cache(None)
    def infer(c):
        ref = catalog.canonical(c)[0]
        paths, _ = engine.transform(
            profile["profiles"][writer][mode], c, ref, "mean", 1.0, guard=0.75
        )
        return (
            calibrate(
                paths, offsets.get(family(c), offsets["all"]), profile["strength"], ref
            )
            if selected
            else paths
        )

    glyphs = []
    for line_no, line in enumerate(lines):
        groups = line.split()
        cursor = 0.0
        for group in groups:
            arranged = place(
                [infer(c) for c in group],
                group,
                direction,
                profile["layout"] if selected else "grid",
                gap,
            )
            shift = np.array(
                [cursor, line_no * 125.0]
                if direction == "horizontal"
                else [-line_no * 125.0, cursor]
            )
            for c, paths in zip(group, arranged, strict=True):
                ids = [s.id for s in catalog.glyphs[c].strokes]
                glyphs.append(
                    {
                        "character": c,
                        "line": line_no + 1,
                        "strokes": [
                            {"id": i, "cubics": (p + shift).round(5).tolist()}
                            for i, p in zip(ids, paths, strict=True)
                        ],
                    }
                )
            axis = int(direction == "vertical")
            cursor += max(p[..., axis].max() for p in arranged[-1]) + 48.0
    return {
        "writer": writer,
        "text": text,
        "method": method,
        "direction": direction,
        "stroke_order": "template_inferred",
        "glyphs": glyphs,
    }


def svg(document):
    curves = [
        np.asarray(s["cubics"])
        for glyph in document["glyphs"]
        for s in glyph["strokes"]
    ]
    points = np.concatenate([p.reshape(-1, 2) for p in curves])
    low, high = points.min(0) - 5, points.max(0) + 5
    x, y = low
    w, h = high - low
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x:.3f} {y:.3f} {w:.3f} {h:.3f}">',
        f"<title>{escape(document['text'])}</title>",
        '<g fill="none" stroke="#17372e" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">',
    ]
    for path in curves:
        start = " ".join(f"{x:.4f}" for x in path[0, 0])
        spans = ["C " + " ".join(f"{x:.4f}" for x in c[1:].ravel()) for c in path]
        lines.append(f'<path d="M {start} {" ".join(spans)}"/>')
    return "\n".join([*lines, "</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--writer", required=True)
    parser.add_argument(
        "--method", choices=("archived", "native_D", "selected"), default="selected"
    )
    parser.add_argument(
        "--direction", choices=("horizontal", "vertical"), default="horizontal"
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path("runs/teacher-retraining/generation-profile.json"),
    )
    parser.add_argument("--reference", type=Path, default=Path("data/kanjivg.zip"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    document = generate(
        read_json(args.profile),
        args.reference,
        args.writer,
        args.text,
        args.method,
        args.direction,
    )
    write_json(args.output.with_suffix(".json"), document)
    atomic_bytes(args.output.with_suffix(".svg"), svg(document).encode())


if __name__ == "__main__":
    main()
