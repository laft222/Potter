"""Portable contact sheets and per-stage overlays from the recorded audit geometry."""

from base64 import b64decode
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..data import atomic_bytes
from ..geometry import CELL
from .metrics import sample

PALETTE = ("#137e79", "#c03e34", "#4664b1", "#99457f", "#875e15", "#3279a8")
TILES = (
    ("original", "Original crop + frame"),
    ("corrected", "Corrected crop"),
    ("threshold", "Page threshold"),
    ("clean", "Small components removed"),
    ("normalized", "Normalized mask"),
    ("normalized_skeleton", "Normalized skeleton"),
    ("normalized_reference", "KanjiVG in 109-unit cell"),
    ("skeleton", "Native skeleton (B/C)"),
    ("branches", "Graph branches (B/C)"),
    ("reference", "KanjiVG in crop coordinates"),
    ("affine", "Global registration"),
    ("matched", "Skeleton correspondence"),
    ("centerline", "Continuous fitted field"),
    ("bezier", "Cubic Bezier encoding"),
    ("refit_candidate", "Ink refit candidate"),
    ("A", "A | Final teacher"),
    ("inverse_mask", "Normalized mask inverse"),
    ("inverse", "A | Original coordinates"),
    ("difference_A", "A | Missing / extra ink"),
    ("B", "B | Direct graph tracing"),
    ("C", "C | Graph + stroke IDs"),
    ("D", "D | Human reference"),
    ("ocr_label_only", "Replace the label only"),
    ("ocr_box_only", "Replace the crop only"),
)


def decode(uri):
    with Image.open(BytesIO(b64decode(uri.split(",", 1)[1]))) as image:
        return image.convert("RGB")


def png(image):
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def thumbnail(image, size=(1280, 1280)):
    result = image.copy()
    result.thumbnail(size, Image.Resampling.LANCZOS)
    return result


def save_page(root, page):
    files = {
        "original": page.original_rgb,
        "resized": page.preparation["resized"],
        "illumination": page.preparation["illumination"],
        "corrected": page.working,
    }
    regions = thumbnail(page.working.convert("RGB"))
    scale = np.asarray(regions.size) / page.working.size
    draw = ImageDraw.Draw(regions)
    for key, items, color in (
        ("lines", page.analysis["lines"], "#087c72"),
        ("characters", page.analysis["regions"], "#50a09b"),
        ("ocr", page.ocr["lines"], "#ac342d"),
        ("ocr_characters", page.ocr["regions"], "#bc7c3c"),
    ):
        for i, r in enumerate(items):
            box = tuple(np.round(np.array(r["box"]) * np.tile(scale, 2)).astype(int))
            draw.rectangle(
                box, outline=color, width=2 if key in {"lines", "ocr"} else 1
            )
            if key in {"lines", "ocr"}:
                draw.text(
                    (box[0], max(0, box[1] - 12)),
                    f"{'OCR' if key == 'ocr' else 'P'} {i}",
                    fill=color,
                )
    files["regions"] = regions
    for name, image in files.items():
        atomic_bytes(root / "pages" / page.id / f"{name}.png", png(thumbnail(image)))


def render_tile(row, name, size=(266, 176)):
    canvas = Image.new("RGB", size, "#f8f7f2")
    layers = row["layers"]
    bounds = row["size"]
    draw = ImageDraw.Draw(canvas)
    crop_bg = "raw_aligned"
    original = name in {"original", "inverse"}
    if original:
        crop_bg = "original"
        x0, y0, x1, y1 = row["original_box"]
        bounds = [x1 - x0, y1 - y0]
    if name in layers:
        crop_bg = name
    if name == "normalized_reference":
        crop_bg = "normalized"
    if crop_bg not in layers or (name.startswith("ocr_") and name not in row["stages"]):
        draw.text((12, 25), "Unavailable for this crop", fill="#39474c")
        return canvas
    if name.startswith("normalized") or name == "normalized_reference":
        bounds = [CELL, CELL]
    src = decode(layers[crop_bg])
    width, height = src.size
    scale = min((size[0] - 12) / width, (size[1] - 12) / height)
    extent = [max(1, round(width * scale)), max(1, round(height * scale))]
    start = (np.asarray(size) - extent) // 2
    canvas.paste(
        src.resize(
            extent,
            Image.Resampling.NEAREST
            if name in layers and name not in {"original", "corrected", "raw_aligned"}
            else Image.Resampling.BICUBIC,
        ),
        tuple(start),
    )
    mapping = np.asarray(extent) / bounds

    def coords(points):
        return [tuple(p) for p in np.asarray(points) * mapping + start]

    def mark(p, color, radius=2):
        x, y = coords([p])[0]
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    def path(points, color, width=1):
        xy = coords(points)
        if len(xy) > 1:
            draw.line(xy, fill=color, width=width, joint="curve")
        elif xy:
            mark(points[0], color)

    if original:
        polygon = (
            np.asarray(row["original_polygon"]) - row["original_box"][:2]
        ).tolist()
        path([*polygon, polygon[0]], "#137e79", 2)
    if name == "branches":
        for piece in row["branches"]:
            path(piece["points"], PALETTE[(piece["id"] - 1) % len(PALETTE)])
        for p in row["vertices"]["junctions"]:
            mark(p, "#c03e34", 3)
        for p in row["vertices"]["endpoints"]:
            mark(p, "#137e79")
    if name == "matched":
        for match in row.get("matches", []):
            for a, b in zip(match["from"][::3], match["to"][::3], strict=True):
                path([a, b], "#bd5d21")
                mark(b, "#bd5d21")
    group = row["stages"].get(name, row["methods"].get(name, {}))
    polylines = group.get("lines", [])
    if name == "normalized_reference":
        polylines = sample([np.asarray(p) for p in row.get("cell_reference", [])])
    if name == "inverse":
        polylines = row["methods"]["A"]["original_lines"]
    if name == "D" and not polylines:
        draw.rectangle((0, 0, *size), fill="#f8f7f2")
        draw.text((12, 25), "Awaiting human review", fill="#39474c")
    if name == "bezier":
        for curve in group.get("cubics", []):
            for segment in curve:
                path(segment, "#aab6bf")
                for p in segment[1:3]:
                    mark(p, "#6c83a2", 1.8)
    ids = group.get("ids", list(range(1, len(polylines) + 1)))
    for number, p in zip(ids, polylines, strict=True):
        color = PALETTE[(number - 1) % len(PALETTE)]
        path(p, color, 2)
        mark(p[0], color, 2.5)
        x, y = coords([p[-1]])[0]
        draw.rectangle((x - 2, y - 2, x + 2, y + 2), outline=color, width=1)
    for event in group.get("crossings", []):
        mark(event["point"], "#ad342b", 3)
    return canvas


def montage(row):
    w, h = 270, 200
    cols = 6
    height = ((len(TILES) + cols - 1) // cols) * h
    image = Image.new("RGB", (cols * w, height + 82), "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.text(
        (12, 9),
        f"{row['sample']} | {row['writer']}  |  {row['reference_strokes']} reference strokes  |  deskew {row['page_correction_deg']:.1f} deg",
        fill="#142b30",
        font=ImageFont.load_default(size=18),
    )
    draw.text(
        (12, 32),
        "Blue ink = uncovered, red ink = extra | Circles = starts, squares = ends | Original image and threshold masks are proxies",
        fill="#344d51",
        font=ImageFont.load_default(size=14),
    )
    data = row.get("normalization", {})
    scale = data.get("px_per_cell", [])
    extent = " x ".join(str(n) for n in row["size"])
    ratio = row["stage_metrics"]["paper_ink"].get("log_aspect")
    transform = " x ".join(f"{x:.3f}" for x in scale)
    draw.text(
        (12, 54),
        f"Working crop: {extent} px | cell to working: {transform} px/unit | ink log aspect: {ratio:.3f}"
        if ratio is not None
        else f"Working crop: {extent} px",
        fill="#344d51",
        font=ImageFont.load_default(size=14),
    )
    for i, (name, label) in enumerate(TILES):
        x, y = (i % cols) * w, (i // cols) * h + 82
        image.paste(render_tile(row, name), (x, y))
        draw.text(
            (x + 7, y + 177),
            label,
            fill="#142b30",
            font=ImageFont.load_default(size=14),
        )
    return image


def overlays(row):
    image = Image.new("RGB", (4 * 265, 2 * 207), "white")
    draw = ImageDraw.Draw(image)
    for r in range(2):
        for i, name in enumerate(
            ("original", "A", "B", "C")
            if not r
            else ("inverse", "difference_A", "difference_B", "difference_C")
        ):
            image.paste(render_tile(row, name, (265, 178)), (i * 265, 207 * r))
            draw.text(
                (i * 265 + 8, 207 * r + 181),
                {
                    "difference_B": "B | Missing / extra ink",
                    "difference_C": "C | Missing / extra ink",
                }.get(name, dict(TILES).get(name, name)),
                fill="#142b30",
                font=ImageFont.load_default(size=14),
            )
    return image


def distribution(root, method_rows, stage_rows):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), layout="constrained")
    for axis, key, title in zip(
        axes[:2],
        ("ink_iou", "outside_raw"),
        ("Overlap with original ink", "Trajectory points outside original ink"),
        strict=True,
    ):
        for method, color in zip("ABC", PALETTE, strict=False):
            values = sorted(
                float(r[key])
                for r in method_rows
                if r["method"] == method and r.get(key) not in ("", None)
            )
            axis.step(
                values,
                np.arange(1, len(values) + 1) / len(values),
                where="post",
                label=f"{method} (n={len(values)})",
                color=color,
            )
        axis.set_title(title, fontsize=10)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1.02)
        axis.set_ylabel("Fraction of crops")
        axis.grid(alpha=0.2)
        axis.legend(loc="lower right", fontsize=8)
    stages = ("reference", "affine", "centerline", "bezier", "A")
    data = [
        [
            float(r["ink_iou"])
            for r in stage_rows
            if r["stage"] == key and r.get("ink_iou") not in ("", None)
        ]
        for key in stages
    ]
    axes[2].boxplot(
        data, tick_labels=["KanjiVG", "Affine", "Field", "Bezier", "A"], showfliers=True
    )
    axes[2].set(title="A pipeline: ink overlap", ylabel="Tube IoU", ylim=(0, 1))
    axes[2].grid(axis="y", alpha=0.2)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150, facecolor="white")
    plt.close(fig)
    atomic_bytes(root / "examples" / "error-distribution.png", buffer.getvalue())
