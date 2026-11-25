"""Render comparable stroke documents and connect them to the existing motion simulator."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from ..data import atomic_bytes, write_json
from ..export import path_data, svg_root, xml
from ..geometry import CELL, Stroke
from ..phase2.output import Generator
from ..phase12.outputs import stroke_record
from ..phase21.model import Controls, VariationEngine
from ..phase22.render import pure_svg, rasterize_svg
from ..phase22.service import Studio
from .benchmark import ALL_METHODS, NAMES
from .data import LETTER
from .geometry import decode, score

ADVANCE = 115
MARGIN = 12


def document(data, case, text, method, *, columns=18, seed=22326, overrides=None):
    glyphs, events = [], []
    row = col = max_columns = 0
    for c in text:
        if c == "\n":
            row += 1
            col = 0
            continue
        if col >= columns:
            row += 1
            col = 0
        origin = np.array([MARGIN + ADVANCE * col, MARGIN + ADVANCE * row])
        col += 1
        max_columns = max(max_columns, col)
        if c in {" ", "　"}:
            continue
        glyph = data.glyphs[c]
        if c == "。":
            curves, learned = [s.cubics for s in glyph.strokes], "shared_punctuation"
        else:
            entry = case["glyphs"][c]
            curves, learned = entry["curves"][method], entry["status"]
        if overrides is not None:
            curves = overrides[len(glyphs)]
        ids = (
            glyph.strokes
            if method not in {"sdt"}
            else tuple(
                Stroke(f"SDT-{i + 1}", None, (), np.asarray(v))
                for i, v in enumerate(curves)
            )
        )
        index = len(glyphs)
        strokes = [
            stroke_record(stroke, np.asarray(curve) + origin, i)
            for i, (stroke, curve) in enumerate(zip(ids, curves, strict=True), 1)
        ]
        for stroke in strokes:
            pen = {"glyph_index": index, "stroke_id": stroke["stroke_id"]}
            events.extend(
                [
                    {
                        **pen,
                        "action": "move",
                        "pen_state": "up",
                        "position": stroke["start"],
                    },
                    {
                        **pen,
                        "action": "lower",
                        "pen_state": "down",
                        "position": stroke["start"],
                    },
                    {**pen, "action": "trace_curve", "pen_state": "down"},
                    {
                        **pen,
                        "action": "lift",
                        "pen_state": "up",
                        "position": stroke["end"],
                    },
                ]
            )
        glyphs.append(
            {
                "character": c,
                "glyph_index": index,
                "origin": origin.tolist(),
                "strokes": strokes,
                "training_status": learned,
            }
        )
    return {
        "kind": "mixed-script-stroke-document",
        "schema_version": 1,
        "coordinate_system": {
            "size": [
                max_columns * ADVANCE + 2 * MARGIN,
                (row + 1) * ADVANCE + 2 * MARGIN,
            ],
            "cell": CELL,
        },
        "text": text,
        "seed": seed,
        "variant": 0,
        "strength": 0.0,
        "method": method,
        "writer_id": case["writer"],
        "writer_provenance": {"name": case["writer"], "kind": "font_estimated_support"},
        "source": data.source,
        "model_sha256": {
            "sdt": case["sdt_checkpoint_sha256"],
            "reference": data.source["archive_sha256"],
        }.get(method, case["plotter_checkpoint_sha256"]),
        "phase23": {
            "budget": case["budget"],
            "support": case["support"],
            "method": method,
            "sdt_checkpoint_sha256": case["sdt_checkpoint_sha256"]
            if method in {"sdt", "hybrid"}
            else None,
        },
        "glyphs": glyphs,
        "pen_events": events,
    }


def export(directory, name, doc):
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / f"{name}.json", doc)
    svg = directory / f"{name}.svg"
    atomic_bytes(svg, pure_svg(doc))
    rasterize_svg(svg, directory / f"{name}.png")


def comparison_sheet(directory, name, titled_docs):
    width = max(doc["coordinate_system"]["size"][0] for _, doc in titled_docs)
    heights = [doc["coordinate_system"]["size"][1] + 47 for _, doc in titled_docs]
    root = svg_root(width + 22, sum(heights) + 10)
    root.append(
        xml(
            "rect", width=str(width + 22), height=str(sum(heights) + 10), fill="#ffffff"
        )
    )
    y = 23
    for (title, doc), height in zip(titled_docs, heights, strict=True):
        label = xml(
            "text",
            x="24",
            y=str(y),
            fill="#000000",
            **{"font-family": "Noto Sans CJK JP", "font-size": "16"},
        )
        label.text = title
        root.append(label)
        section = xml("g", transform=f"translate(11 {y + 9})")
        for glyph in doc["glyphs"]:
            for stroke in glyph["strokes"]:
                section.append(
                    xml(
                        "path",
                        d=path_data(np.asarray(stroke["curve_parameters"]["segments"])),
                        fill="none",
                        stroke="#000000",
                        **{
                            "stroke-width": "3.2",
                            "stroke-linecap": "round",
                            "stroke-linejoin": "round",
                        },
                    )
                )
        root.append(section)
        y += height
    file = directory / f"{name}.svg"
    atomic_bytes(
        file, ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)
    )
    rasterize_svg(file, directory / f"{name}.png", dpi=128)


def gallery(settings, output, dataset, shelf, raw, seed):
    output = Path(output)
    case = shelf["klee-50"]
    example = output / "examples"
    title = "感謝おカナ森議"
    mixed, figures = [], []
    for method in (*ALL_METHODS, "target"):
        figures.append(
            (NAMES[method], document(dataset, case, title, method, seed=seed))
        )
        if method == "target":
            continue
        text = document(dataset, case, LETTER, method, seed=seed)
        mixed.append((NAMES[method], text))
        export(example / "letter", method, text)
    comparison_sheet(example, "glyph-comparison", figures)
    comparison_sheet(example, "letter-comparison", mixed)
    cards = [
        {
            "label": "見本の推定軌跡（先頭8字）",
            "document": document(
                dataset,
                {
                    **case,
                    "glyphs": {
                        c: {
                            "status": "seen",
                            "curves": {"target": dataset.curves(c, d)},
                        }
                        for c, d in dataset.figures("klee", 50)[:8]
                    },
                },
                "".join(case["support"][:8]),
                "target",
                seed=seed,
            ),
        },
        *[{"label": label, "document": doc} for label, doc in figures],
    ]
    comparison_sheet(
        example, "support-and-results", [(x["label"], x["document"]) for x in cards]
    )
    # The same Phase 2.1 variation engine is used for the letter default.
    gen = Generator(
        dataset.gen.plan,
        output / "models/klee-50.json.gz",
        "hierarchical",
        style="faithful",
    )
    existing = VariationEngine(gen, Controls(variation=1.0), False)
    repetition = "感" * 8
    varied = existing.document(repetition, seed, 1, 8)[0]
    fixed = document(dataset, case, repetition, "sdt", seed=seed)
    kvg = [s.cubics for s in dataset.glyphs["感"].strokes]
    sdt_repeat = [decode(d["tokens"], kvg)[0] for d in raw["runs"]["klee-50-repeat"]]
    sampled = document(
        dataset, case, repetition, "sdt", seed=seed, overrides=sdt_repeat
    )
    repeats = [
        ("階層RBF・Phase 2.1の揺らぎ（共通の見本50字）", varied),
        ("SDT・同じ50字（各回同一の貪欲復号）", fixed),
        ("SDT・各回15字を再抽出（共通プール50字）", sampled),
    ]
    comparison_sheet(example, "repetition", repeats)
    first = sdt_repeat[0]
    native = case["glyphs"]["感"]["curves"]["hierarchical"]
    variation = {
        "plotter_mean_deviation_from_canonical": float(
            np.mean(
                [
                    score(
                        [
                            np.asarray(s["curve_parameters"]["segments"])
                            - row["origin"]
                            for s in row["strokes"]
                        ],
                        [np.asarray(c) for c in native],
                    )["glyph_chamfer"]
                    for row in varied["glyphs"]
                ]
            )
        ),
        "sdt_greedy_same_input": 0.0,
        "sdt_support_resampling_mean_shape_chamfer": float(
            np.mean([score(x, first)["glyph_chamfer"] for x in sdt_repeat[1:]])
        ),
        "sdt_support_resampling_counts": [len(x) for x in sdt_repeat],
        "note": "Not repeated real writing or sampling the learned SDT mixture.",
    }
    write_json(
        output / "repetition.json",
        {
            **variation,
            "documents": [{"label": label, "document": doc} for label, doc in repeats],
        },
    )
    # Smoke both simulation modes using external strokes with arbitrary pen-lift count.
    sample = document(dataset, case, "感謝", "sdt", seed=seed)
    studio = Studio(settings, output)
    movement = studio.motion(sample, dataset.gen, ("gesture", "a1"))
    write_json(output / "motion-smoke.json", {"document": sample, "motion": movement})
