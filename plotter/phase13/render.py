"""Ballpoint-like preview ink, separate from the centerline and pen events."""
import json
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

from ..data import atomic_bytes, write_json
from ..export import path_data, svg_root, write_png, xml
from ..geometry import arc_samples

INK_COLOR = "#253140"
PAPER_COLOR = "#fcfbf8"
INK_WIDTH = 1.75
STYLES = ("uniform", "tapered")


def nib(t, style):
    if style == "tapered":
        # A modest arclength taper as a rendering experiment. Pressure and speed remain unknown.
        return INK_WIDTH * np.interp(t, [0, .12, .72, 1.], [.75, 1.06, 1.00, .63])
    return np.full_like(t, INK_WIDTH)


def outline(curve, style):
    points = arc_samples(curve, 128)
    tangent = np.gradient(points, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-7)
    radius = .5*nib(np.linspace(0, 1, len(points)), style)
    edge = normal*radius[:, None]
    return points, points+edge, points-edge, radius


def svg(document, curves, ink):
    width, height = document["coordinate_system"]["size"]
    root = svg_root(width, height)
    metadata = xml("metadata")
    keys = ("source", "writer_id", "writer_provenance", "model_sha256", "seed", "variant")
    metadata.text = json.dumps({**{key: document[key] for key in keys}, "ink_preview": ink}, ensure_ascii=False)
    root.append(metadata)
    cursor = 0
    for glyph in document["glyphs"]:
        group = xml("g", **{"data-glyph": glyph["character"], "data-index": str(glyph["glyph_index"])})
        for stroke in glyph["strokes"]:
            curve = curves[cursor]
            cursor += 1
            order = str(stroke["stroke_order"])
            center = xml("path", d=path_data(curve), fill="none", stroke=INK_COLOR,
                         **{"stroke-width": str(INK_WIDTH), "stroke-linecap": "round",
                            "stroke-linejoin": "round", "data-order": order, "data-role": "centerline"})
            if ink == "uniform":
                group.append(center)
                continue
            center.set("visibility", "hidden")
            group.append(center)
            arc, left, right, radius = outline(curve, ink)
            edge = np.concatenate((left, right[::-1]))
            group.append(xml("polygon", fill=INK_COLOR, points=" ".join(f"{x:.3f},{y:.3f}" for x, y in edge),
                             **{"data-role": "ink-preview"}))
            for i in (0, -1):
                group.append(xml("circle", fill=INK_COLOR, cx=str(arc[i, 0]), cy=str(arc[i, 1]),
                                 r=str(radius[i]), **{"data-role": "ink-preview"}))
        root.append(group)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def paint(curves, size, ink="uniform", output_scale=1.5):
    width, height = size
    scale = 3
    if width*height*scale**2 > 42_000_000:
        raise ValueError("Page is too large for PNG. Split the text across several exports")
    canvas = Image.new("RGB", (max(1, round(width*scale)), max(1, round(height*scale))), PAPER_COLOR)
    draw = ImageDraw.Draw(canvas)
    for curve in curves:
        points, left, right, radius = outline(curve, ink)
        if ink == "uniform":
            draw.line(list(map(tuple, points*scale)), fill=INK_COLOR, width=round(INK_WIDTH*scale), joint="curve")
        else:
            draw.polygon(list(map(tuple, np.concatenate((left, right[::-1]))*scale)), fill=INK_COLOR)
        for i in (0, -1):
            x, y = points[i]*scale
            r = radius[i]*scale
            draw.ellipse((x-r, y-r, x+r, y+r), fill=INK_COLOR)
    return canvas.resize((max(1, round(width*output_scale)), max(1, round(height*output_scale))), Image.Resampling.LANCZOS)


def export_document(folder, name, document, curves, ink):
    if ink not in STYLES:
        raise ValueError("Unknown preview ink")
    files = {kind: f"{name}.{kind}" for kind in ("json", "svg", "png")}
    document = {**document, "ink_preview": {"style": ink, "nominal_width": INK_WIDTH, "nib": "round",
                "width_parameter": "normalized_arclength", "pressure": None, "velocity": None}}
    canvas = paint(curves, document["coordinate_system"]["size"], ink)
    write_json(folder / files["json"], document)
    atomic_bytes(folder / files["svg"], svg(document, curves, ink))
    write_png(folder / files["png"], canvas,
              {key: document[key] for key in ("writer_id", "source", "model_sha256", "variant", "ink_preview")})
    return files
