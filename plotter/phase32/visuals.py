"""Comparison of page regions and fixed-estimator teachers on the same source pixels."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..data import atomic_bytes, read_json

FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
COLORS = {
    "A": "#4150a7",
    "B": "#186a68",
    "C": "#3d6fac",
    "D": "#a75915",
    "E": "#b03749",
    "F": "#895bb4",
    "G": "#267541",
}


def png(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def panel(page, case):
    tile = 204
    image = Image.new("RGB", (tile * 7, 520), "#ffffff")
    draw = ImageDraw.Draw(image)
    font = (
        ImageFont.truetype(str(FONT), 15)
        if FONT.is_file()
        else ImageFont.load_default(size=15)
    )

    def label(x, y, value):
        if not FONT.is_file():
            value = "".join(c if ord(c) < 128 else f" U+{ord(c):04X} " for c in value)
        draw.text((x, y), value, font=font, fill="#183130")

    label(
        12,
        9,
        f"JaWildText {case['id']} | {case['fold']} | transcript {case['expected'] or '-'} | {case['writer']}",
    )
    box = case.get("teacher_box") or case.get("proxy_box")
    for i, code in enumerate("ABCDEFG"):
        x = i * tile
        token = case["methods"][code]
        label(x + 8, 37, f"{code}  {token['char'] or '-'}")
        label(x + 8, 57, str(token.get("status") or token.get("kind") or ""))
        if token["box"]:
            crop = page.working.crop(token["box"]).convert("RGB")
            crop.thumbnail((tile - 20, 165), Image.Resampling.LANCZOS)
            image.paste(
                crop, (x + (tile - crop.width) // 2, 84 + (165 - crop.height) // 2)
            )
        else:
            label(x + 8, 108, "No image region")
        if not box:
            continue
        current = case["teacher"].get(code)
        crop = page.working.crop(box).convert("RGB")
        factor = min((tile - 22) / max(1, crop.width), 150 / max(1, crop.height))
        size = tuple(max(1, round(a * factor)) for a in crop.size)
        loc = np.array([x + (tile - size[0]) // 2, 294 + (150 - size[1]) // 2])
        crop = crop.resize(size, Image.Resampling.BILINEAR)
        image.paste(crop, tuple(loc))
        if current:
            for path in current["lines"]:
                coords = [tuple(p) for p in np.asarray(path) * factor + loc]
                if len(coords) >= 2:
                    draw.line(coords, fill=COLORS[code], width=2)
            label(x + 8, 461, f"Ink IoU {current['scores']['ink_iou']:.3f}")
        else:
            label(x + 8, 461, "Teacher unavailable")
    label(
        12,
        266,
        "Same evaluation crop for all teacher overlays | full curves use each method's label and region",
    )
    return image


def save_gallery(study, pages, catalog):
    selected = []
    groups = [
        [
            r
            for r in catalog
            if r["teacher"] and r["fold"] == "test" and r["correction"] == "fixed"
        ],
        [
            r
            for r in catalog
            if r["teacher"] and r["fold"] == "test" and r["correction"] == "harmed"
        ],
        [r for r in catalog if r["changed"] and r["fold"] == "test"],
        [r for r in catalog if r["changed"] and r["fold"] == "validation"],
        [
            r
            for r in catalog
            if r["changed"] and r["teacher"] and r["fold"] == "validation"
        ],
        [
            r
            for r in catalog
            if r["teacher"] and r["cut_changed"] and r["fold"] == "test"
        ],
        [
            r
            for r in catalog
            if r["teacher"] and r["expected"] != r["ocr"] and r["fold"] == "test"
        ],
        [r for r in catalog if r["legacy_sample"] == "jawild/34/18"],
        [
            r
            for r in catalog
            if r["prior_crop_rejection"]
            and r["fold"] == "test"
            and r["quality"] >= 0.85
        ],
    ]
    for candidates in groups:
        selected.extend(r["id"] for r in candidates[:2])
    selected = list(dict.fromkeys(selected))
    for name in selected:
        case = read_json(study.out / "cases" / f"{name}.json")
        atomic_bytes(
            study.out / "examples" / f"{name}.png",
            png(panel(pages[case["page"]], case)),
        )
    return selected
