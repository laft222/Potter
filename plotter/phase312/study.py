"""Compare roles, stroke-importance ablations and held prose for Phase 3.12."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.spatial.distance import cdist

from ..data import read_json, write_json
from ..designed_hand import page as base_page
from ..designed_hand.kana import BASIC, PUNCTUATION, SMALL, VOICED
from ..designed_hand.kanji import CORE
from ..designed_hand.model import Hand as BaseHand
from ..designed_hand.study import CONFIRMATION, TARGET, TEXTS, UNKNOWN, rows
from ..geometry import arc_samples
from ..natural_hand.assets import acquire
from ..natural_hand.experiment import montage
from ..natural_hand.render import png, raster
from ..observed_hand.study import vector
from ..rhythm.experiment import recognition, union
from ..stroke_evaluate import export_csv
from .glyphs import STYLES, Hand
from .page import document, part_ranges

LONG = (
    "林の近くまで歩いて、早く開く店を見つけました。\n"
    "窓の外には川があり、水の音が聞こえました。\n"
    "店の人と少し話し、帰りに手紙を出しました。\n"
    "また明るい日に、この道を通ってみたいです。"
)
CASES = {
    "four-lines": TARGET,
    "letter": TEXTS["letter"],
    "note": "注記を読みました。\n早く帰る日は河原を通ります。\n机の上に手紙を置きます。",
    "long": LONG,
    "prior-misread": CONFIRMATION["confirm-post"],
    "diagnostics": "河原の近くに村があります。\n早朝の森を歩き、気づいたことを注記します。",
}
HELD = {
    "held-river": "河口の林を抜け、早めに村へ向かいました。\n午後の予定に短い注記を添えます。",
    "held-letter": "先日は森の案内をありがとうございました。\n道で見た花を思い出しながら手紙を書きます。",
    "held-note": "早めに机を片づけました。\n注記を読んでから、木のそばで待っていてください。",
}
FINAL_HELD = {
    "final-letter": "河原を歩いてから、お手紙を読みました。\n木のそばでお話ししたことを思い出しました。",
    "final-memo": "早めに村を出ます。\n河口を見たら、林の近くで注記を読みます。",
}
ROLES = "木林森村想河注早"
FOCUS = "にこたせ海話道"
TRANSFER = UNKNOWN + "森村想相淋枯"
COLORS = ("#285b73", "#a5543c", "#43755c", "#916e39", "#795680")


def draw_axis(draw, offset, paths, part_ranges_, *, importance=False, scores=()):
    yscale = 0.91
    for number, (paths_idx, palette) in enumerate(part_ranges_):
        for at in paths_idx:
            p = arc_samples(paths[at], 45) * yscale + offset
            strength = scores[at] if importance else None
            color = (
                ("#214e63" if strength["protected"] else "#c2693c")
                if importance
                else COLORS[palette % len(COLORS)]
            )
            weight = (
                3 if not importance else max(2, round(1.6 + strength["salience"] * 2.5))
            )
            draw.line([tuple(v) for v in p], fill=color, width=weight, joint="curve")
            a, b = p[0]
            draw.ellipse((a - 2.2, b - 2.2, a + 2.2, b + 2.2), fill=color)
            if importance:
                draw.text(
                    (a + 2.7, b - 11),
                    str(at + 1),
                    font=ImageFont.load_default(size=10),
                    fill=color,
                )


def role_sheet(base, hands, out, chars, title):
    label = ImageFont.load_default(size=16)
    fontpath = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    jp = ImageFont.truetype(str(fontpath), 23) if fontpath.is_file() else label
    image = Image.new("RGB", (132 + 108 * len(chars), 476), "#f5f4ef")
    draw = ImageDraw.Draw(image)
    for i, char in enumerate(chars):
        x = 118 + 108 * i
        draw.text(
            (x + 32, 10),
            char if fontpath.is_file() else f"{ord(char):X}",
            fill="#264341",
            font=jp,
        )
        for j, (name, hand) in enumerate((("Phase 3.11", base), *hands.items())):
            y = 42 + 105 * j
            if i == 0:
                draw.text((14, y + 39), name, fill="#264341", font=label)
            draw.rectangle((x, y, x + 102, y + 98), fill="white")
            glyph = hand.glyph(char, joined=name != "neat")
            ranges = [
                (range(sl.start, sl.stop), n if title == "roles" else 0)
                for n, (_, sl) in enumerate(part_ranges(glyph))
            ]
            if title == "motions":
                ranges = [(range(n, n + 1), n) for n in range(len(glyph.curves))]
            draw_axis(draw, np.array([x + 5, y + 4]), glyph.curves, ranges)
    png(image, out / f"{title}.png")


def importance_sheet(hand, text, layout, out):
    ink = document(hand, text, replace(layout, parser="off"))
    image = Image.new("RGB", (124 + 113 * len(text), 151), "#f5f4ef")
    draw = ImageDraw.Draw(image)
    draw.text(
        (8, 54), "Protected", fill="#214e63", font=ImageFont.load_default(size=16)
    )
    draw.text((8, 76), "Details", fill="#c2693c", font=ImageFont.load_default(size=16))
    for k, glyph in enumerate(ink["glyphs"]):
        curves = [np.asarray(s["cubics"]) for s in glyph["strokes"]]
        points = np.concatenate([arc_samples(p, 31) for p in curves])
        center = (points.min(0) + points.max(0)) / 2
        pos = np.array([123 + 113 * k, 18])
        draw.rectangle((*pos, *(pos + [104, 115])), fill="white")
        local = [p - center + [55, 60] for p in curves]
        draw_axis(
            draw,
            pos,
            local,
            [(range(len(local)), 0)],
            importance=True,
            scores=glyph["strokes"],
        )
    png(image, out / "importance.png")


def support_metrics(page):
    shapes = [g["strokes"] for g in page["glyphs"]]
    strokes = [p for glyph in shapes for p in glyph]
    gaps = [
        gap
        for gap in page.get("spacing", [])
        if not gap["punctuation"] and not gap["space"]
    ]
    within = [g["optical_gap"] for g in gaps if not g["boundary"]]
    boundary = [g["optical_gap"] for g in gaps if g["boundary"]]
    return {
        "glyphs": len(shapes),
        "contacts": len(page["pen_sequences"]),
        "edited_glyphs": sum(
            bool(g.get("role_changes") or g.get("trimmed_details"))
            for g in page["glyphs"]
        ),
        "trimmed_details": sum(g.get("trimmed_details", 0) for g in page["glyphs"]),
        "protected": sum(p.get("protected", False) for p in strokes),
        "mean_optical_within": mean(within) if within else None,
        "mean_optical_boundary": mean(boundary) if boundary else None,
        "boundary_count": len(boundary),
        "minimum_bbox_gap": min((g["bbox_gap"] for g in gaps), default=None),
        "maximum_seam": max(
            (
                float(
                    np.linalg.norm(
                        np.asarray(p["cubics"])[1:, 0]
                        - np.asarray(p["cubics"])[:-1, -1],
                        axis=1,
                    ).max()
                )
                for p in strokes
                if len(p["cubics"]) > 1
            ),
            default=0,
        ),
    }


def role_metrics(base, hand):
    rows_ = []
    for c in ROLES:
        for method, font in (("3.11", base), ("3.12", hand)):
            g = font.glyph(c)
            points = [
                np.concatenate([arc_samples(p, 47) for p in part.curves])
                for part in g.parts
            ]
            for i, part in enumerate(g.parts):
                rows_.append(
                    {
                        "char": c,
                        "method": method,
                        "part": part.name,
                        "role": part.role,
                        "order": i + 1,
                        "strokes": len(part.curves),
                        "glyph_signature": sha256(
                            np.round(np.concatenate(part.curves), 5).tobytes()
                        ).hexdigest()[:12],
                        "ink_gap_to_rest": min(
                            (
                                float(cdist(points[i], p).min())
                                for j, p in enumerate(points)
                                if i != j
                            ),
                            default=None,
                        ),
                        "width": float(np.ptp(points[i][:, 0])),
                        "height": float(np.ptp(points[i][:, 1])),
                        "head_angle": float(
                            np.degrees(
                                np.arctan2(
                                    *(part.curves[0][0, 1] - part.curves[0][0, 0])[::-1]
                                )
                            )
                        ),
                    }
                )
    return rows_


def experiment(out, name, comparisons):
    frame = union([page for _, page in comparisons])
    pictures = []
    for method, page in comparisons:
        im = raster(page, 0.72, frame=frame)
        png(im, out / f"{name}-{method}.png")
        pictures.append((method, im))
    montage(pictures, out / f"{name}.png")
    return frame


def ablate(hand, layout, out):
    text = "相手と話をし、森を歩きます。\n早い時間に河口を見ました。"
    normal = document(hand, text, layout, uniform=True)
    comparison = [("baseline", normal)]
    audit = []
    # Same glyphs, layout and source text. Replace only one stroke per chosen glyph.
    selectors = {
        "drop-detail": lambda s: (not s["protected"], -s["salience"]),
        "drop-major": lambda s: (s["protected"], s["salience"]),
    }
    for name, selector in selectors.items():
        altered = deepcopy(normal)
        for g in altered["glyphs"]:
            if (
                g["character"] not in "相森話早河"
                or len({s["protected"] for s in g["strokes"]}) != 2
            ):
                continue
            index, target = max(
                enumerate(g["strokes"]), key=lambda pair: selector(pair[1])
            )
            if not selector(target)[0]:
                continue
            audit.append(
                {
                    "method": name,
                    "char": g["character"],
                    "stroke": target["order"],
                    "score": target["salience"],
                    "protected": target["protected"],
                }
            )
            del g["strokes"][index]
        comparison.append((name, altered))
    experiment(out, "ocr-ablation", comparison)
    export_csv(out / "ocr-ablation-edits.csv", audit)
    return [(f"ocr-ablation-{name}", text, False) for name, _ in comparison]


def adult(out, base, hand, layout, history):
    source = Path("runs/phase3.0/sources")
    if (source / "22.jpg").exists() and (source / "manifest.json").exists():
        row = read_json(source / "manifest.json")["pages"]["22"]["polygons"][0]
        xy = np.asarray(row["polygon"])
        with Image.open(source / "22.jpg") as photo:
            original = (
                ImageOps.exif_transpose(photo)
                .convert("RGB")
                .crop((*np.floor(xy.min(0) - 5), *np.ceil(xy.max(0) + 5)))
            )
        original.thumbnail((1410, 230))
        doc = [
            ("3.11", base_page.document(base, row["text"], uniform=True)),
            ("3.12", document(hand, row["text"], layout, uniform=True)),
        ]
        frame = union([p for _, p in doc])
        montage(
            [("JaWildText / original manuscript", original)]
            + [(name, raster(p, 0.72, frame=frame)) for name, p in doc],
            out / "adult-manuscript.png",
        )
    if history:
        with Image.open(history) as photo:
            original = photo.convert("RGB")
        generated = raster(
            document(
                hand,
                "お手紙をありがとう。\n近くで会えますか。\nいつでもどうぞ。",
                layout,
                direction="vertical",
            ),
            0.63,
        )
        original.thumbnail((700, generated.height), Image.Resampling.LANCZOS)
        montage(
            [("Natsume Soseki / original letter", original), ("Phase 3.12", generated)],
            out / "adult-letter.png",
            side_by_side=True,
        )


def study(reference, shaping, layout, out, ocr, ndl, history):
    base = BaseHand(reference)
    hands = {s: Hand(reference, s, shaping) for s in STYLES}
    regular = hands["fluent"]
    flat = replace(layout, parser="off")
    tasks = []
    shape_rows, gap_rows, inventory = [], [], []
    for style, hand in hands.items():
        chars = BASIC + "".join(VOICED) + "".join(SMALL) + CORE + "".join(PUNCTUATION)
        doc = document(hand, rows(chars, 12), flat)
        png(raster(doc, 0.80), out / f"alphabet-{style}.png")
        for char in chars:
            a, b = base.glyph(char), hand.glyph(char, joined=style != "neat")
            match = len(a.curves) == len(b.curves) and all(
                np.array_equal(p, q) for p, q in zip(a.curves, b.curves)
            )
            inventory.append(
                {
                    "style": style,
                    "character": char,
                    "changed_geometry": not match,
                    "contacts_311": len(a.curves),
                    "contacts_312": len(b.curves),
                }
            )
    export_csv(out / "inventory.csv", inventory)
    role_sheet(base, hands, out, ROLES, "roles")
    role_sheet(base, hands, out, FOCUS, "motions")
    importance_sheet(regular, "相想早河注", layout, out)
    export_csv(out / "roles.csv", role_metrics(base, regular))
    experiment(
        out,
        "unseen",
        [
            ("Phase 3.11", base_page.document(base, rows(TRANSFER, 9), uniform=True)),
            ("3.12 Fluent", document(regular, rows(TRANSFER, 9), flat, uniform=True)),
        ],
    )
    export_csv(
        out / "transfer.csv",
        [
            {
                "char": c,
                "style": style,
                "source": h.glyph(c).source,
                "roles": "/".join(p.name for p in h.glyph(c).parts),
                "changes": ",".join(h.plan(c, "learned", True)[1]),
            }
            for c in TRANSFER
            for style, h in hands.items()
        ],
    )
    tasks.extend(ablate(regular, layout, out))

    for case, text in (CASES | HELD | FINAL_HELD).items():
        baseline = base_page.document(base, text, uniform=True)
        variants = [
            ("3.11", baseline),
            ("fluent-flat", document(regular, text, flat, uniform=True)),
        ]
        variants.extend(
            (style, document(hand, text, layout, uniform=True))
            for style, hand in hands.items()
        )
        if layout.parser == "ginza" and case in {"note", "long", *FINAL_HELD}:
            variants.append(
                (
                    "fluent-wide",
                    document(
                        regular,
                        text,
                        replace(layout, phrase_gap=layout.phrase_gap * 2),
                        uniform=True,
                    ),
                )
            )
        frame = experiment(out, case, variants)
        for method, page in variants:
            shape_rows.append({"case": case, "method": method, **support_metrics(page)})
            gap_rows.extend(
                dict(row, case=case, method=method) for row in page.get("spacing", [])
            )
            if (
                (
                    case
                    in {
                        "four-lines",
                        "note",
                        "prior-misread",
                        "held-river",
                        "held-letter",
                        "held-note",
                    }
                    and method in {"3.11", "fluent", "fluent-flat", "quick"}
                )
                or (
                    (case == "long" or case in FINAL_HELD)
                    and method in {"3.11", "fluent", "fluent-flat", "fluent-wide"}
                )
                or (case == "note" and method == "fluent-wide")
            ):
                tasks.append((f"{case}-{method}", text, False))
        if case == "four-lines":
            ink = document(regular, text, layout)
            png(raster(ink, 0.84), out / "fluent-ink.png")
            png(raster(ink, 0.84, centerlines=True), out / "fluent-center.png")
            vector(out, "fluent", ink)
            write_json(out / "bunsetsu.json", ink["bunsetsu"])
        if case == "long":
            montage(
                [
                    (label, raster(page, 0.72, frame=frame))
                    for label, page in variants
                    if label in {"fluent-flat", "fluent", "fluent-wide"}
                ],
                out / "bunsetsu-comparison.png",
            )
        print(
            case,
            {label: support_metrics(p)["contacts"] for label, p in variants},
            flush=True,
        )
    v = document(
        regular,
        "森の近くから\n早めに戻ります。\n河口の道を通ります。",
        layout,
        direction="vertical",
    )
    png(raster(v, 0.76), out / "vertical.png")
    adult(out, base, regular, layout, history)
    export_csv(out / "documents.csv", shape_rows)
    export_csv(out / "spacing.csv", gap_rows)
    if ocr or ndl:
        assets = Path("runs/natural-hand/assets")
        acquire(assets, True)
        scores = recognition(tasks, out, assets, ndl=False)
        export_csv(out / "tesseract.csv", scores)
        if ndl:
            subset = [
                r
                for r in tasks
                if r[0].startswith(
                    (
                        "prior-misread-",
                        "held-river-",
                        "four-lines-",
                        "ocr-ablation-",
                        "final-",
                    )
                )
                and not r[0].endswith(("-quick", "-fluent-flat", "-fluent-wide"))
            ]
            scores += [
                entry
                for entry in recognition(subset, out, assets, ndl=True)
                if entry["recognizer"] == "NDLOCR-Lite"
            ]
        export_csv(out / "recognition.csv", scores)
