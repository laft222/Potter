"""Pen-trajectory interchange format and vector/raster previews."""

import json
from io import BytesIO
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

from .data import atomic_bytes, glyph_code, write_json
from .geometry import CELL, WIDTH_KNOTS, evaluate
from .raster import rasterize

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)
PALETTE = ("#005b83", "#b14d14", "#185f3b", "#842b5c", "#5f4e92", "#404040")


def xml(tag, **attributes):
    return ET.Element(f"{{{SVG_NS}}}{tag}", attributes)


def svg_root(width, height):
    return xml("svg", viewBox=f"0 0 {width} {height}", width=str(width), height=str(height))


def path_data(curve):
    def point(p):
        return f"{p[0]:.6f},{p[1]:.6f}"

    segments = ["C " + " ".join(point(p) for p in segment[1:]) for segment in curve]
    return " ".join([f"M {point(curve[0, 0])}", *segments])


def append_paths(parent, glyph, prediction, colored=False):
    for i, (stroke, curve, width) in enumerate(zip(glyph.strokes, prediction.curves(glyph), prediction.radii)):
        attrs = {"d": path_data(curve), "fill": "none",
                 "stroke": PALETTE[i % len(PALETTE)] if colored else "#17181b",
                 "stroke-width": f"{2 * np.median(width):.3f}", "stroke-linecap": "round",
                 "stroke-linejoin": "round", "data-stroke-order": str(i+1),
                 "data-stroke-id": stroke.id}
        parent.append(xml("path", **attrs))


def svg_metadata(root, glyph, metadata):
    entry = xml("metadata")
    entry.text = json.dumps({"reference": glyph.source, **metadata}, ensure_ascii=False)
    root.append(entry)


def write_svg(path, glyph, prediction, metadata):
    root = svg_root(CELL, CELL)
    svg_metadata(root, glyph, metadata)
    append_paths(root, glyph, prediction, colored=True)
    atomic_bytes(path, ET.tostring(root, encoding="utf-8", xml_declaration=True))


def write_comparison_svg(path, glyph, panels, metadata):
    width = CELL + 12
    root = svg_root(width * len(panels), CELL + 26)
    svg_metadata(root, glyph, metadata)
    for index, (label, prediction) in enumerate(panels):
        group = xml("g", transform=f"translate({width * index + 6} 19)")
        frame = xml("rect", x="0", y="0", width=str(CELL), height=str(CELL),
                    fill="#ffffff", stroke="#dddddd")
        title = xml("text", x="0", y="-5", **{"font-size": "8", "font-family": "sans-serif"})
        title.text = label
        group.extend([frame, title])
        append_paths(group, glyph, prediction, colored=True)
        root.append(group)
    atomic_bytes(path, ET.tostring(root, encoding="utf-8", xml_declaration=True))


def trajectory(glyph, prediction, kind, metadata, writer_id=None):
    curves = prediction.curves(glyph)
    strokes, events = [], []
    for index, (stroke, curve, params, radius) in enumerate(zip(glyph.strokes, curves, prediction.local_params,
                                                               prediction.radii), 1):
        start = curve[0, 0].tolist()
        end = curve[-1, -1].tolist()
        events.extend([
            {"action": "move", "pen_state": "up", "position": start, "stroke_id": stroke.id},
            {"action": "lower", "pen_state": "down", "position": start, "stroke_id": stroke.id},
            {"action": "trace_curve", "pen_state": "down", "stroke_id": stroke.id},
            {"action": "lift", "pen_state": "up", "position": end, "stroke_id": stroke.id},
        ])
        strokes.append({
            "stroke_id": stroke.id, "stroke_order": index, "stroke_direction": "start_to_end",
            "start": start, "end": end, "component_path": list(stroke.component_path),
            "reference_stroke_ids": [stroke.id], "reference_type": stroke.kind,
            "curve_type": "piecewise_cubic_bezier",
            "curve_parameters": {"segments": curve.tolist(), "parameterization": "uniform_by_segment"},
            "deformation_parameters": {"translation": params[:2].tolist(), "scale_delta": float(params[2]/CELL),
                                       "rotation_linear_term": float(params[3]/CELL),
                                       "interior_displacement_controls": params[4:].reshape(2, 2).tolist()},
            "ink_radius_profile": None if metadata.get("geometry_only") else {
                "knots": WIDTH_KNOTS.tolist(), "radii": radius.tolist(), "role": "static_preview"},
            "confidence": None,
            "pressure": None, "velocity": None, "acceleration": None, "timestamp": None,
        })
    relations = []
    for r in glyph.relationships:
        a, b = glyph.strokes[r.first], glyph.strokes[r.second]
        actual_gap = evaluate(curves[r.first], r.t_first) - evaluate(curves[r.second], r.t_second)
        relations.append({"type": r.kind, "stroke_ids": [a.id, b.id],
                          "parameters": [r.t_first, r.t_second],
                          "reference_offset": r.gap.tolist(), "output_offset": actual_gap.tolist()})
    return {
        "schema_version": 1, "kind": kind, "character": glyph.character, "unicode": glyph_code(glyph.character),
        "writer_id": writer_id, "coordinate_system": {"units": "writing_cell", "origin": "top_left",
                                                         "x": "right", "y": "down", "width": CELL, "height": CELL},
        "components": list(glyph.components), "strokes": strokes, "pen_events": events,
        "deformation_parameters": {
            "glyph_affine": dict(zip(("dx", "dy", "scale_x_delta", "scale_y_delta", "skew_x", "skew_y"),
                                     np.r_[prediction.global_params[:2], prediction.global_params[2:] / CELL].tolist())),
            "pivot": [CELL / 2, CELL / 2],
        },
        "structural_relationships": relations, "confidence": prediction.confidence,
        "metadata": {"reference": glyph.source, **metadata},
    }


def write_png(path, image, metadata=None):
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    if metadata:
        info.add_itxt("plotter", json.dumps(metadata, ensure_ascii=False))
    buffer = BytesIO()
    image.save(buffer, format="PNG", pnginfo=info)
    atomic_bytes(path, buffer.getvalue())


def preview(curves, radii, resolution):
    ink = rasterize(curves, radii, resolution, antialias=2)
    image = Image.new("RGB", ink.size, "white")
    image.paste("#17181b", (0, 0, *ink.size), ink)
    return image


def export_glyph(stem, glyph, prediction, formats, kind, metadata, writer_id, resolution):
    if "json" in formats:
        write_json(stem.with_suffix(".json"), trajectory(glyph, prediction, kind, metadata, writer_id))
    if "svg" in formats:
        write_svg(stem.with_suffix(".svg"), glyph, prediction, metadata)
    if "png" in formats:
        image = preview(prediction.curves(glyph), prediction.radii, max(resolution, 144))
        write_png(stem.with_suffix(".png"), image, {"reference": glyph.source, **metadata})


def displacement_preview(glyph, prediction, size):
    thin = np.full((len(glyph.strokes), 7), 0.65)
    old = [stroke.cubics for stroke in glyph.strokes]
    new = prediction.curves(glyph)
    image = Image.new("RGB", (size, size), "white")
    image.paste("#b3bdc8", (0, 0, size, size), rasterize(old, thin, size, antialias=2))
    image.paste("#005a82", (0, 0, size, size), rasterize(new, thin, size, antialias=2))
    draw = ImageDraw.Draw(image)
    t = np.linspace(0, 1, 8)
    for base, curve in zip(old, new):
        before = evaluate(base, t) * size / CELL
        after = evaluate(curve, t) * size / CELL
        for a, b in zip(before, after):
            draw.line([tuple(a), tuple(b)], fill="#b45421", width=1)
            draw.ellipse((b[0]-1, b[1]-1, b[0]+1, b[1]+1), fill="#b45421")
    return image
