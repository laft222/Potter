"""Reproduce paired glyph audits and fixed-scale Studio comparisons."""

import argparse
import csv
import json
import string
import tomllib
from collections import Counter
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.distance import cdist

from ..data import Reference
from ..designed_hand.kanji import CORE
from ..designed_hand.model import Glyph, Part, bounds
from ..geometry import arc_samples
from ..phase312.glyphs import Hand as Phase312
from ..phase312.glyphs import Settings
from .hand import Hand
from .structure import categories, components

SUPPLEMENT = {
    "hiragana": "".join(map(chr, range(0x3041, 0x3097))),
    "katakana": "".join(map(chr, range(0x30A1, 0x30FB))),
    "digits": string.digits,
    "latin": string.ascii_letters,
    "symbols": "".join(
        dict.fromkeys(
            "。、・「」『』！？：；…ー※〒（）［］＋−＝°％＆＠♪" + string.punctuation
        )
    ),
}
LABELS = {
    "phase312": "Phase 3.12",
    "phase70": "Phase 7.0",
    "dictionary": "部品辞書・検査なし",
}
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BLUE = "#1b3140"
PAPER = "#fffcf5"


def font(size):
    return ImageFont.truetype(FONT, size, index=0)


def geometry(curves, reference, partitions=()):
    """Compare contact topology at fixed scale, only with ordered correspondences."""
    cloud = np.concatenate([arc_samples(c, 19) for c in curves])
    target = np.concatenate([arc_samples(c, 19) for c in reference])
    size, target_size = np.ptp(cloud, axis=0), np.ptp(target, axis=0)
    reference_distance = float(cdist(cloud, target).min(axis=1).mean())
    extent = float(
        np.max(np.abs(np.log(np.maximum(size, 1) / np.maximum(target_size, 1))))
    )
    grid = np.clip((cloud / 100 * 12).astype(int), 0, 11)
    occupancy = len(set(map(tuple, grid)))
    lost = added = None
    part_offset = None
    if len(curves) == len(reference):
        n = len(curves)
        old = cdist(target, target).reshape(n, 19, n, 19).min(axis=(1, 3))
        new = cdist(cloud, cloud).reshape(n, 19, n, 19).min(axis=(1, 3))
        lost = int(np.tril((old <= 1.7) & (new > 4), -1).sum())
        added = int(np.tril((old >= 5.0) & (new < 1.25), -1).sum())
        offset = (cloud - target).reshape(n, 19, 2).mean(axis=1)
        if partitions:
            part_offset = max(
                float(np.linalg.norm(np.median(offset[list(group)], axis=0)))
                for group in partitions
            )
    return {
        "strokes": len(curves),
        "stroke_delta": len(curves) - len(reference),
        "lost_contacts": lost,
        "added_contacts": added,
        "extent_log": round(extent, 4),
        "part_offset": round(part_offset, 4) if part_offset is not None else None,
        "grid_cells": occupancy,
        "reference_distance": round(reference_distance, 4),
        "outside_cell": bool((cloud < 0).any() or (cloud > 100).any()),
    }


def audit_flags(metrics):
    """Screen geometry for review. Counts and extents cannot establish variant validity."""
    flags = []
    if metrics["stroke_delta"]:
        flags.append("stroke-count-review")
    if metrics["lost_contacts"] or metrics["added_contacts"]:
        flags.append("contact-review")
    if metrics["part_offset"] is not None and metrics["part_offset"] > 13:
        flags.append("component-offset-review")
    if metrics["extent_log"] > 0.55 or metrics["outside_cell"]:
        flags.append("extent-review")
    return flags


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def shape(hand, char):
    try:
        return hand.glyph(char, "learned", True)
    except (ValueError, KeyError):
        return None


def exact_strokes(curves, reference):
    """Count Bézier paths with the same control points at export precision."""

    def keys(paths):
        return Counter((curve.shape, np.round(curve, 5).tobytes()) for curve in paths)

    return sum((keys(curves) & keys(reference)).values())


def collect(reference, hands, chars, cfg, out):
    rows, glyphs, refs = [], {}, {}
    file = (out / "vectors.jsonl").open("w", encoding="utf-8")
    with file:
        for index, (char, script) in enumerate(chars.items()):
            ref = reference.read(char) if reference.has(char) else None
            curves = tuple(s.cubics * (100 / 109) for s in ref.strokes) if ref else ()
            refs[char] = curves
            graph = components(ref, curves) if ref else ()
            radical, structure = categories(ref, graph) if ref else ("", "")
            partitions = tuple(
                n.indices
                for n in graph
                if n.depth <= 1
                and n.name
                and 1 < len(n.indices) < len(curves)
                and not n.fragment
            )
            tags = (
                "focus"
                if char in cfg["focus"]
                else "held"
                if char in cfg["held"]
                else "designed"
                if char in CORE
                else "inventory"
            )
            for name, hand in hands.items():
                glyph = shape(hand, char)
                if glyph:
                    glyphs[name, char] = glyph
                metrics = (
                    geometry(glyph.curves, curves, partitions)
                    if glyph and curves
                    else {
                        "strokes": len(glyph.curves) if glyph else 0,
                        "stroke_delta": None,
                        "lost_contacts": None,
                        "added_contacts": None,
                        "extent_log": 0,
                        "part_offset": None,
                        "grid_cells": None,
                        "reference_distance": None,
                        "outside_cell": False,
                    }
                )
                warnings = audit_flags(metrics) if glyph else ["unsupported"]
                trace = (
                    hand.plan(char, "learned", True)[1]
                    if glyph and isinstance(hand, Hand)
                    else ()
                )
                row = {
                    "character": char,
                    "codepoint": f"U+{ord(char):04X}",
                    "script": script,
                    "split": tags,
                    "method": name,
                    "radical": radical,
                    "structure": structure,
                    "reference_strokes": len(curves),
                    "source": glyph.source if glyph else "unsupported",
                    "reference_strokes_retained": (
                        exact_strokes(glyph.curves, curves) if glyph and curves else 0
                    ),
                    "component_templates": sum(
                        d.method == "role-template" for d in trace
                    ),
                    "anchored_components": sum(
                        d.method == "anchored-motion" for d in trace
                    ),
                    "learned_motions": sum(d.method == "learned-motion" for d in trace),
                    "parts_rejected": sum(d.method == "retained" for d in trace),
                    **metrics,
                    "flags": "|".join(warnings),
                }
                rows.append(row)
                if glyph:
                    file.write(
                        json.dumps(
                            {
                                **row,
                                "decisions": [asdict(d) for d in trace],
                                "parts": [
                                    {
                                        "name": p.name,
                                        "role": p.role,
                                        "authored": p.authored,
                                        "cubics": [
                                            c.round(5).tolist() for c in p.curves
                                        ],
                                    }
                                    for p in glyph.parts
                                ],
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
            if (index + 1) % 250 == 0:
                print(f"{index + 1} / {len(chars)}", flush=True)
    return rows, glyphs, refs


def scores(rows):
    result = {
        "total": len(rows),
        "unsupported": sum(r["source"] == "unsupported" for r in rows),
        "full_reference": sum(r["source"] == "KanjiVG fallback" for r in rows),
        "mixed": sum(
            "kanjivg" in r["source"].lower() and r["source"] != "KanjiVG fallback"
            for r in rows
        ),
        "template_count": sum(r["component_templates"] for r in rows),
        "anchored_count": sum(r["anchored_components"] for r in rows),
        "learned_count": sum(r["learned_motions"] for r in rows),
        "total_strokes": sum(r["strokes"] for r in rows),
        "reference_strokes_retained": sum(
            r["reference_strokes_retained"] for r in rows
        ),
        "compared_topology": sum(r["lost_contacts"] is not None for r in rows),
        "contact_flags": sum("contact-review" in r["flags"] for r in rows),
        "extent_flags": sum("extent-review" in r["flags"] for r in rows),
        "offset_flags": sum("component-offset-review" in r["flags"] for r in rows),
        "count_flags": sum("stroke-count-review" in r["flags"] for r in rows),
    }
    return result


def grouped(rows):
    groups = {}
    for row in rows:
        for dimension, value in (
            ("script", row["script"]),
            ("split", row["split"]),
            ("radical", row["radical"]),
            ("structure", row["structure"]),
            ("source", row["source"]),
            (
                "stroke_band",
                (
                    str((row["reference_strokes"] - 1) // 5 * 5 + 1)
                    if row["reference_strokes"]
                    else "0"
                ),
            ),
        ):
            groups.setdefault((row["method"], dimension, value), []).append(row)
    return [
        dict(method=method, dimension=dimension, group=value, **scores(records))
        for (method, dimension, value), records in sorted(groups.items())
    ]


def draw_glyph(canvas, glyph, at, scale, width=2, color=BLUE):
    if not glyph:
        return
    d = ImageDraw.Draw(canvas)
    for curve in glyph:
        xy = arc_samples(curve, 85) * scale + at
        pts = list(map(tuple, xy))
        d.line(pts, fill=color, width=width, joint="curve")
        for x, y in (pts[0], pts[-1]):
            r = width / 2
            d.ellipse((x - r, y - r, x + r, y + r), fill=color)


def gallery(chars, glyphs, filename, *, methods=("phase312", "phase70"), cols=7):
    width, height = 114, 110
    scale = 2
    rows = (len(chars) + cols - 1) // cols
    image = Image.new(
        "RGB",
        (cols * width * scale, (48 + rows * (28 + height * len(methods))) * scale),
        PAPER,
    )
    d = ImageDraw.Draw(image)
    d.text(
        (20, 16),
        "   /   ".join(LABELS.get(key, key) for key in methods),
        font=font(25),
        fill=BLUE,
    )
    for i, char in enumerate(chars):
        x = (i % cols) * width * scale
        y = (44 + i // cols * (28 + height * len(methods))) * scale
        d.text(
            (x + 12, y + 7), f"{char}  U+{ord(char):04X}", font=font(22), fill="#3f5965"
        )
        for row, method in enumerate(methods):
            lower = y + (25 + row * height) * scale
            d.rectangle(
                (x + 8, lower, x + width * scale - 8, lower + 198),
                outline="#ddd9d0",
                width=1,
            )
            glyph = glyphs.get((method, char))
            if glyph is not None:
                mark = (
                    "K"
                    if glyph.source == "KanjiVG fallback"
                    else "+"
                    if "kanjivg" in glyph.source.lower()
                    else ""
                )
                if mark:
                    d.text(
                        (x + width * scale - 28, lower + 7),
                        mark,
                        font=font(18),
                        fill="#875634",
                    )
                draw_glyph(image, glyph.curves, np.array([x + 12, lower]), 1.94, 5)
            else:
                d.text((x + 74, lower + 66), "未対応", font=font(24), fill="#875634")
    image.resize(
        (image.width // scale, image.height // scale), Image.Resampling.LANCZOS
    ).save(filename, optimize=True)


def compare_roles(glyphs, selected, out):
    records = []
    for method in ("phase312", "phase70"):
        for char in selected:
            glyph = glyphs.get((method, char))
            if glyph is None:
                continue
            for part in glyph.parts:
                if (
                    part.name not in {"木", "言", "氵", "⻌", "忄", "心"}
                    or len(part.curves) < 2
                ):
                    continue
                routes = [arc_samples(c, 35) for c in part.curves]
                length = np.array(
                    [np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in routes]
                )
                direction = np.array([p[-1] - p[0] for p in routes])
                horizontal = direction[
                    (direction[:, 0] > 3)
                    & (abs(direction[:, 1]) < direction[:, 0] * 0.4)
                ]
                slopes = np.degrees(np.arctan2(horizontal[:, 1], horizontal[:, 0]))
                box = bounds(part.curves)
                records.append(
                    {
                        "method": method,
                        "char": char,
                        "part": part.name,
                        "role": part.role,
                        "width": round(box[2] - box[0], 4),
                        "height": round(box[3] - box[1], 4),
                        "stroke_count": len(routes),
                        "horizontal_slope_deg": round(float(np.median(slopes)), 3)
                        if len(slopes)
                        else None,
                        "last_length_share": round(float(length[-1] / length.sum()), 4),
                        "last_angle_deg": round(
                            float(np.degrees(np.arctan2(*direction[-1][::-1]))), 3
                        ),
                    }
                )
    write_csv(out / "roles.csv", records)


def failures(rows, glyphs, out):
    by_engine = {(r["method"], r["character"]): r for r in rows}
    changed, remaining = [], []
    for row in rows:
        if row["method"] != "phase70" or row["script"] != "joyo":
            continue
        baseline = by_engine["phase312", row["character"]]
        if baseline["lost_contacts"] is None or row["lost_contacts"] is None:
            continue
        before = baseline["lost_contacts"] + baseline["added_contacts"]
        after = row["lost_contacts"] + row["added_contacts"]
        if before > after and row["source"] != "KanjiVG fallback":
            changed.append((before - after, row["character"]))
        if after:
            remaining.append((after, row["character"]))
    ordered = lambda pairs: "".join(
        c for _, c in sorted(pairs, key=lambda v: (-v[0], v[1]))[:7]
    )
    best, worst = ordered(changed), ordered(remaining)
    gallery(best, glyphs, out / "improved.png")
    gallery(worst, glyphs, out / "remaining.png")
    return {"improved_contact_examples": best, "remaining_contact_examples": worst}


def negative_controls(glyphs, refs, out):
    char = "計"
    reference = refs[char]
    g = glyphs["phase70", char]
    c = g.curves
    size = len(next(p for p in g.parts if p.name == "言").curves)
    foreign = glyphs["phase70", "河"].curves[:3]
    alien_style = tuple(
        p * [0.85, 1] + [(p[..., 1].mean() - 52) * 0.07, 0] for p in c[:size]
    )
    tests = {
        "original": c,
        "missing_speech": c[size:],
        "extreme_shear": tuple(
            p + np.stack(((p[..., 1] - 50) * 0.9, p[..., 0] * 0), axis=-1) for p in c
        ),
        "foreign_component": foreign + c[size:],
        "false_join": (np.concatenate((c[0], c[1])), *c[2:]),
        "shifted_component": tuple(p + [22, 0] for p in c[:size]) + c[size:],
        "mixed_same_structure": alien_style + c[size:],
    }
    rows = []
    variants = {}
    for name, curves in tests.items():
        m = geometry(
            curves, reference, (tuple(range(size)), tuple(range(size, len(c))))
        )
        seam = any(
            float(np.linalg.norm(p[1:, 0] - p[:-1, -1], axis=-1).max(initial=0)) > 0.01
            for p in curves
        )
        rows.append(
            {
                "test": name,
                **m,
                "disconnected_path": seam,
                "flags": "|".join(audit_flags(m)),
            }
        )
        variants[name, char] = Glyph((Part(char, "", curves, False),), name)
    write_csv(out / "negative-controls.csv", rows)
    gallery(char, variants, out / "negative-controls.png", methods=tuple(tests), cols=1)


def documents(settings, out, config):
    from ..studio.ocr import inspect
    from ..studio.service import Service

    service = Service(config)
    rows = []
    try:
        for key, document in settings.items():
            renders = []
            for method in ("phase312", "phase70"):
                text = document["text"]
                item = service.normalize(
                    {
                        "text": text,
                        "settings": {k: v for k, v in document.items() if k != "text"}
                        | {
                            "glyph_engine": method,
                            "variation": 0,
                            "ruling": "none",
                        },
                    }
                )
                update = lambda *_: None
                page = service.run(item, 0, "preview", update, update)
                png, *_ = service.run(item, 0, "png", update, update)
                svg, *_ = service.run(item, 0, "svg", update, update)
                (out / f"{key}-{method}.svg").write_bytes(svg)
                image = Image.open(BytesIO(png)).convert("RGB")
                renders.append(image)
                recognized = None
                if service.metadata()["ocr"]:
                    expected = "".join(
                        g["character"] for g in page["document"]["glyphs"]
                    )
                    recognized = inspect(
                        image,
                        expected,
                        document.get("direction") == "vertical",
                        service.ocr_models,
                    )
                rows.append(
                    {
                        "document": key,
                        "method": method,
                        "pages": page["count"],
                        "glyphs": len(page["document"]["glyphs"]),
                        "seconds": page["summary"]["seconds"],
                        "warnings": json.dumps(
                            Counter(w["code"] for w in page["warnings"]),
                            ensure_ascii=False,
                        ),
                        "ocr_cer": recognized["cer"] if recognized else None,
                        "ocr_text": recognized["text"] if recognized else None,
                    }
                )
            # Use one crop for both versions to keep the same paper coordinates.
            w, h = renders[0].size
            ink = [
                im.convert("L").point(lambda pixel: 255 if pixel < 215 else 0).getbbox()
                for im in renders
            ]
            if all(ink):
                crop = (
                    max(0, min(box[0] for box in ink) - 32),
                    max(0, min(box[1] for box in ink) - 32),
                    min(w, max(box[2] for box in ink) + 32),
                    min(h, max(box[3] for box in ink) + 32),
                )
                renders = [im.crop(crop) for im in renders]
                w, h = renders[0].size
            sheet = Image.new("RGB", (w * 2 + 34, h + 58), "#e9eee9")
            d = ImageDraw.Draw(sheet)
            for i, (method, image) in enumerate(
                zip(("phase312", "phase70"), renders, strict=True)
            ):
                x = 10 + i * (w + 14)
                d.text((x, 9), LABELS[method], font=font(28), fill=BLUE)
                sheet.paste(image, (x, 45))
            sheet.thumbnail((2000, 2000), Image.Resampling.LANCZOS)
            sheet.save(out / f"{key}.png", optimize=True)
    finally:
        service.close()
    write_csv(out / "documents.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("phase70.toml"))
    parser.add_argument("--out", type=Path, default=Path("runs/phase7.0"))
    parser.add_argument("--documents-only", action="store_true")
    parser.add_argument("--glyphs-only", action="store_true")
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    root = args.config.resolve().parent
    spec = cfg["audit"]
    if not args.documents_only:
        joyo = "".join((root / spec["joyo"]).read_text().split())
        if len(set(joyo)) != len(joyo) or len(joyo) != 2136:
            parser.error("The jōyō list must have exactly 2,136 unique characters")
        chars = dict.fromkeys(joyo, "joyo")
        for script, additions in SUPPLEMENT.items():
            chars.update(dict.fromkeys(additions, script))
        with Reference(root / spec["reference"]) as reference:
            hands = {
                "phase312": Phase312(reference, "fluent", Settings()),
                "phase70": Hand(
                    reference, "fluent", Settings(), held_characters=spec["held"]
                ),
                "components": Hand(
                    reference, "fluent", Settings(), method="components"
                ),
                "dictionary": Hand(
                    reference, "fluent", Settings(), method="dictionary"
                ),
            }
            rows, glyphs, refs = collect(reference, hands, chars, spec, args.out)
            write_csv(args.out / "audit.csv", rows)
            write_csv(args.out / "breakdown.csv", grouped(rows))
            summary = {
                name: scores(
                    [r for r in rows if r["method"] == name and r["script"] == "joyo"]
                )
                for name in hands
            }
            (args.out / "summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
            )
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            medoids, training = hands["phase70"].motions
            (args.out / "motion-training.json").write_text(
                json.dumps(
                    {
                        "characters": training,
                        "held": list(spec["held"]),
                        "representatives": {
                            kind: example.character for kind, example in medoids.items()
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
            gallery(spec["focus"], glyphs, args.out / "components.png")
            gallery(spec["held"], glyphs, args.out / "held.png")
            designed = "".join(c for c in joyo if c in CORE)
            gallery(
                designed,
                glyphs,
                args.out / "designed.png",
                methods=("phase70",),
                cols=10,
            )
            negative_controls(glyphs, refs, args.out)
            compare_roles(glyphs, spec["focus"] + spec["held"], args.out)
            examples = failures(rows, glyphs, args.out)
            (args.out / "failure-examples.json").write_text(
                json.dumps(examples, ensure_ascii=False, indent=2) + "\n"
            )
            excluded = Hand(
                reference, "fluent", Settings(), excluded=spec["disabled_components"]
            )
            held_parts = []
            for char in spec["unseen_parts"]:
                label = "部品を除いた生成"
                glyph = shape(excluded, char)
                glyphs[label, char] = glyph
                trace = excluded.plan(char, "learned", True)[1]
                ref_curves = refs[char]
                held_parts.append(
                    {
                        "character": char,
                        "source": glyph.source,
                        "masked_parts": "|".join(
                            sorted(
                                {
                                    d.component
                                    for d in trace
                                    if d.reason == "held-component"
                                }
                            )
                        ),
                        **geometry(glyph.curves, ref_curves),
                    }
                )
            write_csv(args.out / "held-components.csv", held_parts)
            gallery(
                spec["unseen_parts"],
                glyphs,
                args.out / "held-components.png",
                methods=("phase70", "部品を除いた生成"),
                cols=8,
            )
            atlas = args.out / "atlas"
            atlas.mkdir(exist_ok=True)
            for page, start in enumerate(range(0, len(joyo), 144), 1):
                gallery(
                    joyo[start : start + 144],
                    glyphs,
                    atlas / f"joyo-{page:02d}.png",
                    methods=("phase70",),
                    cols=12,
                )
            for script, chars in SUPPLEMENT.items():
                gallery(
                    chars,
                    glyphs,
                    atlas / f"{script}.png",
                    methods=("phase70",),
                    cols=12,
                )
    if not args.glyphs_only:
        documents(cfg["documents"], args.out, root / spec["studio"])


if __name__ == "__main__":
    main()
