"""Uniform-width trajectory exhibits for fixed phrases and component probes."""

from xml.etree import ElementTree

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..data import atomic_bytes, write_json
from ..export import path_data, svg_root, xml
from ..geometry import arc_samples
from ..phase2.data import read_pack
from ..phase22.render import rasterize_svg
from ..phase23.gallery import comparison_sheet, export
from ..phase27.service import Workshop
from . import METHODS
from .corpus import crop_review
from .inference import recursive
from .service import Documents
from .tree import shape_boxes


def hierarchy(directory, trace):
    nodes = trace["nodes"]
    selected = [n for n in nodes if n["kind"] != "stroke" and n["element"]]
    paths = trace["document"]["glyphs"][0]["strokes"]
    width = 640
    row = 143
    height = row * (1 + max(n["depth"] for n in selected)) + 50
    root = svg_root(width, height)
    root.append(xml("rect", width=str(width), height=str(height), fill="white"))
    heading = xml(
        "text", x="24", y="30", **{"font-family": "Noto Sans CJK JP", "font-size": "18"}
    )
    heading.text = "「謝」の構成要素  ·  D 部品配置を先に決定"
    root.append(heading)
    positions = {}
    for depth in range(max(n["depth"] for n in selected) + 1):
        at_level = [n for n in selected if n["depth"] == depth]
        positions.update(
            {
                n["id"]: (
                    round(width * (j + 1) / (len(at_level) + 1)),
                    50 + depth * row,
                )
                for j, n in enumerate(at_level)
            }
        )
    for n in selected:
        x, y = positions[n["id"]]
        parent = n["parent"]
        while parent >= 0 and parent not in positions:
            parent = nodes[parent]["parent"]
        if parent >= 0:
            px, py = positions[parent]
            root.append(
                xml(
                    "path",
                    d=f"M {px},{py + 115} V {py + 127} H {x} V {y}",
                    fill="none",
                    stroke="#575757",
                )
            )
        root.append(
            xml(
                "rect",
                x=str(x - 67),
                y=str(y),
                width="134",
                height="115",
                rx="7",
                fill="white",
                stroke="#b0b0b0",
            )
        )
        caption = xml(
            "text",
            x=str(x),
            y=str(y + 103),
            **{
                "text-anchor": "middle",
                "font-family": "Noto Sans CJK JP",
                "font-size": "12",
            },
        )
        caption.text = f"{n['element']}  ·  {len(n['stroke_indexes'])}画  ·  観測{n['observations']}件"
        root.append(caption)
        lo, hi = np.asarray(n["box"])
        scale = 71 / max(np.max(hi - lo), 1.0)
        center = (lo + hi) / 2
        for i in n["stroke_indexes"]:
            xy = np.asarray(paths[i]["curve_parameters"]["segments"])
            drawn = (xy - center) * scale + [x, y + 46]
            root.append(
                xml(
                    "path",
                    d=path_data(drawn),
                    fill="none",
                    stroke="black",
                    **{
                        "stroke-width": "2.4",
                        "stroke-linecap": "round",
                        "stroke-linejoin": "round",
                    },
                )
            )
    svg = directory / "hierarchy.svg"
    atomic_bytes(
        svg, ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)
    )
    rasterize_svg(svg, directory / "hierarchy.png", dpi=128)


def build(study):
    e = Documents(study)
    output = study.out / "examples"
    for group, text in (
        ("complexity", study.spec["examples"]),
        ("letter", study.spec["letter"]),
        ("complex-paragraph", study.spec["complex"]),
    ):
        methods = tuple("abcdef") if group == "complexity" else ("a", "d", "f", "auto")
        sides = []
        for variant in methods:
            doc = e.render(
                {
                    "text": text,
                    "method": variant,
                    "columns": 18 if group == "complexity" else 26,
                }
            )
            export(output / group, variant, doc)
            sides.append((METHODS[variant], doc))
        comparison_sheet(output / group, "comparison", sides)
        print("gallery", group, flush=True)
    char = "謝"
    probes = e.inspect(char, "d")
    write_json(output / "component-trace.json", probes)
    hierarchy(output, probes)
    a, _ = e.glyph(char, "a")
    t = e.structure(char)
    raw = shape_boxes(t["nodes"], [arc_samples(p, 28) for p in a])
    before, _ = recursive(t, raw, a, e.library, None, "d")
    refs = [s.cubics for s in e.gen.glyphs[char].strokes]
    after, _ = e.glyph(char, "d")
    result, _ = e.glyph(char, "f")
    entries = [(char, 0, 0)]
    charts = []
    for title, paths in (
        ("KanjiVG 基準", refs),
        ("同じ部品をAの配置に適用", before),
        ("D 学習した配置", after),
        ("F 接続と余白の調整", result),
    ):
        x = Workshop.document(
            e,
            char,
            entries,
            [paths],
            [{"route": "component_diagnostic"}],
            e.study.spec["seed"],
            "horizontal",
            {"axes": "reference_cells"},
        )
        charts.append((title, x))
    comparison_sheet(output, "placement", charts)
    review = crop_review()
    approved = set(review["reviewed"]) - set(review["rejected"])
    fit = [
        row
        for row in read_pack(study.out / "test.json.gz")
        if row["sample"].startswith("ingcrowd/") or row["sample"] in approved
    ]
    chosen = {}
    ordered = sorted(
        fit,
        key=lambda r: (-len(e.gen.glyphs[r["character"]].strokes), -r["confidence"]),
    )
    for r in ordered:
        chosen.setdefault(r["character"], r)
    examples = list(chosen.values())[:8]
    if not examples:
        return
    sentence = "".join(r["character"] for r in examples)
    pair = [
        (METHODS[m], e.render({"text": sentence, "method": m, "layout": False}))
        for m in ("a", "b", "d", "e", "f")
    ]
    comparison_sheet(output, "heldout-curves", pair)
    with Image.open(output / "heldout-curves.png") as after:
        frame = Image.new("RGB", (after.width, after.height + 190), "white")
        font = ImageFont.load_default(size=19)
        draw = ImageDraw.Draw(frame)
        draw.text(
            (20, 15),
            "Held-out image crops / JaWildText or IngCrowd",
            font=font,
            fill="black",
        )
        each = frame.width // len(examples)
        for i, r in enumerate(examples):
            if r["sample"].startswith("jawild"):
                folder = study.out / "pages" / r["source_page"]
            else:
                n = int(r["writer"][-3:])
                source = (
                    "phase2.4" if n <= 12 else "phase2.6" if n <= 36 else "phase2.7"
                )
                folder = study.runs / source / "pages" / r["source_page"]
            with Image.open(folder / "working.png") as original:
                cropped = original.crop(r["box"]).convert("RGB")
            cropped.thumbnail((int(each * 0.8), 128))
            frame.paste(cropped, (each * i + (each - cropped.width) // 2, 40))
        frame.paste(after, (0, 190))
        frame.save(output / "heldout-comparison.png")
    write_json(
        output / "heldout-crops.json",
        [
            {
                k: r[k]
                for k in (
                    "sample",
                    "character",
                    "license",
                    "original_polygon",
                    "confidence",
                )
            }
            for r in examples
        ],
    )
