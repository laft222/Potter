"""Fixed-width diagnostic sheets for stroke-only comparisons."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import glyph_code
from .export import PALETTE, write_png
from .geometry import CELL, evaluate, sample_times

METHOD_LABELS = {
    "reference": "KanjiVG", "global": "Global affine", "stroke_geometry": "Per stroke",
    "nonlinear": "Nonlinear", "structure": "Structure", "hybrid": "Hybrid",
}
FOCUS = "トドミすずレぬ"
INK = "#1a3545"
BACKGROUND = "#eef3f5"


@lru_cache(maxsize=12)
def typography(size, bold=False):
    cjk = Path("/usr/share/fonts/opentype/noto") / f"NotoSansCJK-{'Bold' if bold else 'Regular'}.ttc"
    return ImageFont.truetype(str(cjk), size) if cjk.exists() else ImageFont.load_default(size=size)


def arrow(draw, start, end, color):
    start, end = np.asarray(start), np.asarray(end)
    direction = end - start
    length = np.linalg.norm(direction)
    if length < 1e-7:
        return
    u = direction / length
    back = end - 8*u
    normal = np.array([-u[1], u[0]]) * 4
    draw.line([tuple(start), tuple(end)], fill=color, width=2)
    draw.polygon([tuple(end), tuple(back + normal), tuple(back - normal)], fill=color)


def marker(draw, point, color, filled):
    x, y = point
    box = (x-4, y-4, x+4, y+4)
    draw.ellipse(box, fill=color if filled else "white", outline=color, width=2)


def stroke_tile(curves, size=104, *, overlay=None, ordered=False, vectors=False):
    factor = 2
    side = size * factor
    canvas = Image.new("RGB", (side, side), "white")
    draw = ImageDraw.Draw(canvas)
    scale = side / CELL

    def draw_curves(paths, color=None):
        for i, curve in enumerate(paths):
            points = evaluate(curve, sample_times(curve, .6))*scale
            draw.line([tuple(p) for p in points], fill=color or PALETTE[i % len(PALETTE)], width=3,
                      joint="curve")

    if overlay is not None:
        draw_curves(overlay, "#a9b5bd")
    draw_curves(curves, "#057392" if overlay is not None else None)
    if ordered:
        for i, curve in enumerate(curves):
            color = PALETTE[i % len(PALETTE)]
            points = evaluate(curve, [0, .39, .49, 1])*scale
            marker(draw, points[0], color, True)
            marker(draw, points[-1], color, False)
            arrow(draw, points[1], points[2], color)
            draw.text(tuple(points[0] + [5, -13]), str(i+1), fill=color, font=typography(16, True))
    if vectors and overlay is not None:
        for curve, base in zip(curves, overlay):
            where = np.linspace(0, 1, 6)
            for start, end in zip(evaluate(base, where)*scale, evaluate(curve, where)*scale):
                if np.linalg.norm(start-end) > 6:
                    arrow(draw, start, end, "#a64b18")
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def outline_tile(targets_path, glyph, size):
    path = targets_path / "outline" / f"{glyph_code(glyph.character)}.png"
    if path.exists():
        with Image.open(path) as outline:
            return outline.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    return Image.new("RGB", (size, size), "white")


def page(path, items, labels, panels, metadata, notes, size=104):
    margin, row_label = 10, 112
    font = typography(12)
    small = typography(10)
    heading = typography(14, True)
    width = row_label + len(labels)*(size + margin) + 2
    height = 45 + len(items)*(size + 25) + 20 * len(notes)
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for index, label in enumerate(labels):
        draw.text((row_label + index*(size+margin), 10), label, font=heading, fill=INK)
    for row, item in enumerate(items):
        top = 38 + row*(size+25)
        glyph = item["glyph"]
        info = item["row"]
        draw.text((9, top+6), glyph.character, font=typography(20, True), fill=INK)
        draw.text((9, top+38), f"{glyph_code(glyph.character)} / {info['split']}", font=small, fill=INK)
        draw.text((9, top+56), f"fit {info['confidence']:.2f}", font=font, fill=INK)
        for i, (tile, note) in enumerate(panels(item, size)):
            left = row_label + i*(size+margin)
            image.paste(tile, (left, top))
            draw.rectangle((left-1, top-1, left+size, top+size), outline="#bfced5")
            if note:
                draw.text((left, top+size+3), note, font=small, fill=INK)
    for index, note in enumerate(notes):
        draw.text((9, 42 + len(items)*(size+25) + 19*index), note, font=small, fill=INK)
    write_png(path, image, metadata)


def comparison_panels(item, size, directory):
    glyph, methods = item["glyph"], item["methods"]
    yield outline_tile(directory, glyph, size), "Estimation evidence"
    for method in ["reference", "estimated", *[m for m in methods if m != "reference"]]:
        curves = item["target"] if method == "estimated" else methods[method]
        value = item["row"]["methods"].get(method, {}).get("stroke_chamfer")
        yield stroke_tile(curves, size), f"Chamfer {value:.2f}" if value is not None else "Estimated proxy"


def overlay_panels(item, size):
    base = item["methods"]["reference"]
    generated = item["methods"][item["primary"]]
    target = item["target"]
    yield stroke_tile(target, size, overlay=base, vectors=True), "Reference in gray"
    yield stroke_tile(generated, size, overlay=base, vectors=True), "Reference in gray"
    yield stroke_tile(generated, size, overlay=target, vectors=True), "Estimated in gray"
    yield stroke_tile(target, size, ordered=True), "Estimated stroke order"
    yield stroke_tile(generated, size, ordered=True), "Generated stroke order"


def variation_panels(item, size):
    yield stroke_tile(item["target"], size), "Estimated proxy"
    for i, variant in enumerate(item["variants"]):
        score = item["row"]["variants"]["samples"][i]
        yield stroke_tile(variant, size), f"Chamfer {score['stroke_chamfer']:.2f}"


def save_sheets(directory, targets_path, items, methods, metadata):
    held = [it for it in items if it["row"]["split"] == "heldout"]
    focus = [it for c in FOCUS for it in items if it["glyph"].character == c]
    labels = ["Font outline", "KanjiVG", "Estimated", *[METHOD_LABELS[m] for m in methods if m != "reference"]]
    notes = ("Curves share the same writing cell and display width. Distances are measured on centerlines.",
             "Estimated targets come from a static font. Held-out glyphs and fits stay outside model training.")
    overlay_labels = ("Base / Est.", "Base / Gen.", "Est. / Gen.", "Estimate order", "Generated order")
    overlay_notes = ("Gray to blue shows displacement. Filled circles are starts, open circles are ends; arrows indicate direction.",)
    for number, start in enumerate(range(0, len(held), 7), 1):
        group = held[start:start+7]
        page(directory / f"strokes-{number:02d}.png", group, labels,
             lambda it, size: comparison_panels(it, size, targets_path), metadata, notes)
        page(directory / f"overlays-{number:02d}.png", group, overlay_labels, overlay_panels, metadata, overlay_notes)
        page(directory / f"variants-{number:02d}.png", group,
             ("Estimated", *[f"Variant {i}" for i in range(len(group[0]["variants"]))]),
             variation_panels, metadata, ("Variant 0 is the canonical prediction. Display width is fixed.",))
    if focus:
        page(directory / "focus.png", focus, labels, lambda it, size: comparison_panels(it, size, targets_path),
             metadata, notes)
        page(directory / "focus-overlays.png", focus, overlay_labels, overlay_panels, metadata, overlay_notes)
