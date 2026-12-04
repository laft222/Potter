"""Print paired prompt/response sheets and register a photographed response."""

from io import BytesIO
from math import prod
from subprocess import TimeoutExpired
from unicodedata import normalize

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..geometry import arc_samples
from ..phase24.ocr import ink, lines, run_ocr, segment
from ..phase24.service import image_bytes, png64
from ..studio.export import pdf
from . import COLS, GRID, HEIGHT, ROWS, WIDTH, checked_page

PIXELS_PER_MM = 6
COL_W, ROW_H = (GRID[2] - GRID[0]) // COLS, (GRID[3] - GRID[1]) // ROWS
CAPTURE_SIZE = (COL_W * COLS * PIXELS_PER_MM, ROW_H * ROWS * PIXELS_PER_MM)


def printable(reference, raw_pages, check):
    if not isinstance(raw_pages, list) or not 1 <= len(raw_pages) <= 32:
        raise ValueError("印刷する原稿ページを選んでください。")
    pages = [checked_page(p) for p in raw_pages]
    if len({p["id"] for p in pages}) != len(pages):
        raise ValueError("印刷する原稿が重複しています。")

    def sheets():
        for page in pages:
            for prompt in (True, False):
                check()
                yield draw_page(reference, page, prompt).convert("L")

    return pdf(sheets(), WIDTH, HEIGHT)


def draw_page(reference, page, prompt):
    scale = PIXELS_PER_MM
    img = Image.new("RGB", (WIDTH * scale, HEIGHT * scale), "white")
    draw = ImageDraw.Draw(img)
    heading = ImageFont.load_default(size=44)
    body = ImageFont.load_default(size=23)
    name = "REFERENCE" if prompt else "WRITE HERE"
    use = "EVALUATION" if page["holdout"] else "TRAINING"
    draw.text((90, 95), f"S10.4   {name}   {page['number']:02d}", font=heading, fill="#17221e")
    draw.text((90, 164), f"{use}  /  checkpoint {page['stage']}  /  {page['id']}", font=body, fill="#243c34")
    note = "Copy each example in your own handwriting." if prompt else "Photograph the full grid and all four corner marks."
    draw.text((90, 205), note, font=body, fill="#243c34")
    if prompt:
        draw.text((90, 1530), "Stroke examples: KanjiVG / Ulrich Apel and contributors / CC BY-SA 3.0", font=body, fill="#243c34")
        draw.text((90, 1561), "https://kanjivg.tagaini.net/", font=body, fill="#243c34")
    left, top, right, bottom = (v * scale for v in GRID)
    for x, y in ((left, top), (right, top), (right, bottom), (left, bottom)):
        draw.rectangle((x - 7, y - 7, x + 7, y + 7), fill="black")
    for i, row in enumerate(page["rows"]):
        y = top + i * ROW_H * scale
        color = "#dedede"
        width = len(row["text"]) * COL_W * scale if row["kind"] == "cells" else right - left
        draw.rectangle((left, y, left + width, y + ROW_H * scale), outline=color, width=1)
        for j, c in enumerate(row["text"]):
            x = left + j * COL_W * scale
            if j and row["kind"] == "cells":
                draw.line((x, y, x, y + ROW_H * scale), fill=color)
            if not prompt:
                continue
            if reference.has(c):
                paths = [arc_samples(stroke.cubics, 32) for stroke in reference.read(c).strokes]
                if paths:
                    for path in paths:
                        points = path * 0.61 + [x + 12, y + 49]
                        draw.line([tuple(p) for p in points], fill="#284139", width=3)
                    continue
            # Visible codepoint fallback avoids a silently blank prompt in a minimal runtime.
            symbol = {"「": "⌜", "」": "⌟", "−": "-"}.get(c, normalize("NFKC", c))
            if symbol in ("⌜", "⌟"):
                corners = [(x + 27, y + 84), (x + 27, y + 63), (x + 53, y + 63)]
                if symbol == "⌟":
                    corners = [(2 * x + 80 - a, 2 * y + 147 - b) for a, b in corners]
                draw.line(corners, fill="#284139", width=3)
            else:
                draw.text((x + 23, y + 60), symbol if symbol.isascii() else f"U+{ord(c):04X}", font=heading, fill="#243c34")
    return img


def registration(corners, size):
    p = np.asarray(corners, dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all() or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("原稿の四隅を左上から時計回りに選択してください。")
    edge = np.roll(p, -1, axis=0) - p
    following = np.roll(edge, -1, axis=0)
    turns = edge[:, 0] * following[:, 1] - edge[:, 1] * following[:, 0]
    if np.any(turns < 0.005):
        raise ValueError("選択した四隅の順序または範囲を確認してください。")
    w, h = CAPTURE_SIZE
    rows, values = [], []
    for (x, y), (u, v) in zip(((0, 0), (w, 0), (w, h), (0, h)), p * size, strict=True):
        rows.extend(([x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]))
        values.extend((u, v))
    return np.linalg.solve(rows, values)


def scan(reference, payload, detector=None, *, evaluation=False):
    from hashlib import sha256

    from ..phase102.profiles import checked_label

    page = checked_page(payload.get("sheet"))
    if page["holdout"] and not evaluation:
        raise ValueError("評価用紙は学習に登録できません。")
    raw = image_bytes(payload.get("image"))
    with Image.open(BytesIO(raw)) as original:
        if prod(original.size) > 30_000_000:
            raise ValueError("画像は3,000万画素以下にしてください。")
        corrected = ImageOps.exif_transpose(original).convert("L")
    transform = registration(payload.get("corners"), corrected.size)
    img = corrected.transform(CAPTURE_SIZE, Image.Transform.PERSPECTIVE, transform,
                              resample=Image.Resampling.BICUBIC, fillcolor=255)
    # Remove the printed border and keep the interior of each answer row.
    mask = ink(img)
    dy, dx = ROW_H * PIXELS_PER_MM, COL_W * PIXELS_PER_MM
    regions, rows = [], []
    offset = 0
    for i, row in enumerate(page["rows"]):
        text = row["text"]
        y = i * dy
        x0, top, bottom = 6, y + 7, y + dy - 7
        right = (len(text) * dx - 6) if row["kind"] == "cells" else CAPTURE_SIZE[0] - 6
        box = [x0, top, right, bottom]
        rows.append({"text": text, "box": box, "detector_confidence": None})
        if row["kind"] == "cells":
            extracted = [{"character": c, "box": [j * dx + 6, top, (j + 1) * dx - 6, bottom],
                          "segmentation_confidence": 1.0} for j, c in enumerate(text)]
        else:
            extracted = segment(mask, box, text)
        for column, region in enumerate(extracted):
            if not reference.has(region["character"]):
                continue
            x1, y1, x2, y2 = region["box"]
            yy, xx = np.nonzero(mask[y1:y2, x1:x2])
            if len(xx) < 6:
                continue
            tight = [max(x1, x1 + int(xx.min()) - 2), max(y1, y1 + int(yy.min()) - 2),
                     min(x2, x1 + int(xx.max()) + 3), min(y2, y1 + int(yy.max()) + 3)]
            regions.append(region | {"line": i, "box": tight, "text_index": offset + column})
        offset += len(text) + 1
    if not regions:
        raise ValueError("原稿から文字領域を取得できませんでした。")
    recognized, error = "", None
    if detector is not None:
        try:
            _, found = lines(run_ocr(img, detector), img.size)
            recognized = "\n".join(row["text"] for row in found)
        except (ValueError, OSError, TimeoutExpired) as exc:
            error = str(exc)
    expected = "\n".join(row["text"] for row in page["rows"])
    source = {"name": checked_label(payload.get("name"), 80, "プロフィール名"),
              "license": checked_label(payload.get("license"), 200, "原稿の利用条件"),
              "image_sha256": sha256(raw).hexdigest(), "labels": "registered_sheet",
              "sheet": {"id": page["id"], "stage": page["stage"]}}
    return {"analysis": {
        "engine": "S10.4 原稿照合", "engine_revision": "S10.4",
        "orientation": "horizontal", "raw_text": recognized, "text": expected,
        "labels": "registered_sheet", "regions": regions, "lines": rows, "source": source,
        "ocr_error": error, "sheet": page,
        "preprocessing": {"working_size": list(img.size), "working_from_original": np.eye(3).tolist(),
                          "photo_corners": payload["corners"], "coordinates": "registered_sheet"},
    }, "working_png": png64(img)}
