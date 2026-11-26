"""Render the design, compare compositional methods, and measure held text."""

import argparse
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..data import Reference, read_json
from ..geometry import arc_samples
from ..mature_hand.style import Book, source_frames
from ..natural_hand.assets import acquire
from ..natural_hand.evaluate import structure
from ..natural_hand.experiment import montage
from ..natural_hand.generate import Writer
from ..natural_hand.render import png, raster
from ..observed_hand.composition import place_in_cells
from ..observed_hand.study import vector
from ..rhythm.experiment import recognition, union
from ..stroke_evaluate import export_csv
from .kana import BASIC, SMALL, VOICED
from .kanji import COMPOSED, CORE
from .model import Hand, bounds, features
from .page import document

TARGET = (
    "ありがとうございました。\nいつもお世話になっております。\n"
    "またお会いできることを楽しみにしています。\nこれからもよろしくお願いします。"
)
TEXTS = {
    "daily": TARGET,
    "letter": "関さんへ\n先日は、お手紙をありがとうございました。\nまたお会いできることを楽しみにしています。",
    "note": "本は夕方に返します。\n家に帰ったら連絡します。",
    "kana": "ははへ。さきにいって、きれいなはなをみます。\nひるにはかえります。まっていてね。",
    "held-river": "川をわたり、晴れた空を見ました。\n河口に近い道をゆっくり帰ります。",
    "held-send": "家に帰ったら手紙を書きます。\n何を伝えたいか、先に短く記します。",
    "held-work": "休みの日に時計を見て、\n朝のうちに新聞を読みます。",
}
CONFIRMATION = {
    "confirm-walk": "春の林を通って川に出ました。\n向こう岸の家まで歩いて、帰ります。",
    "confirm-post": "日が暮れる前に河原を歩きました。\n明日のことは手紙に書いて送ります。",
}
UNKNOWN = "計記河江何付信晴湖送泉通造油問聞"
FOCUS = "りきさまはほ"
REPEATS = "り り り り り\nき き き き き\nさ さ さ さ さ\nは は は は は"
COLORS = ("#224f74", "#b14f41", "#447660", "#9f752e", "#774769", "#516897")


def rows(chars, n):
    return "\n".join(" ".join(chars[i : i + n]) for i in range(0, len(chars), n))


def render_stack(out, name, items):
    frame = union([doc for _, doc in items])
    pictures = [(label, raster(doc, 0.72, frame=frame)) for label, doc in items]
    montage(pictures, out / f"{name}.png")
    return frame


def stroke_sheet(hand, out):
    fontpath = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font = (
        ImageFont.truetype(str(fontpath), 23)
        if fontpath.is_file()
        else ImageFont.load_default(size=19)
    )
    ink = Image.new("RGB", (1070, 347), "#faf8f3")
    draw = ImageDraw.Draw(ink)
    label = ImageFont.load_default(size=17)
    tests = [(c, "") for c in FOCUS] + [("話", "言"), ("海", "氵"), ("道", "⻌")]
    for col, (char, part) in enumerate(tests):
        x = 113 + 103 * col
        draw.text(
            (x + 16, 12),
            part or char if fontpath.is_file() else f"U+{ord(char):04X}",
            font=font,
            fill="#263e39",
        )
        for row, (title, mode, connected) in enumerate(
            (
                ("Reference", "reference", False),
                ("Separate", "learned", False),
                ("Running", "learned", True),
            )
        ):
            y = 45 + row * 98
            if not col:
                draw.text((12, y + 38), title, font=label, fill="#263e39")
            glyph = hand.glyph(char, mode, connected)
            trace = tuple(
                p for q in glyph.parts if not part or q.name == part for p in q.curves
            )
            if part and mode == "reference":
                trace = next(q.curves for q in hand.components(char) if q.name == part)
            if part:
                box = bounds(trace)
                trace = tuple(
                    (p - (box[:2] + box[2:]) / 2) * (79 / np.max(box[2:] - box[:2]))
                    + [49, 50]
                    for p in trace
                )
            draw.rectangle((x + 1, y + 2, x + 100, y + 95), fill="white")
            for i, path in enumerate(trace):
                color = COLORS[i % len(COLORS)]
                points = arc_samples(path, 63) * 0.91 + [x + 3, y + 2]
                draw.line(
                    [tuple(v) for v in points], fill=color, width=3, joint="curve"
                )
                a, b = points[0]
                draw.ellipse((a - 2.2, b - 2.2, a + 2.2, b + 2.2), fill=color)
    png(ink, out / "stroke-order.png")


def examples(hand, chars):
    for char in chars:
        targets = {(n, r): np.array(box, dtype=float) for n, r, *box in COMPOSED[char]}
        for part in hand.components(char):
            key = part.name, part.role
            if key in targets and part.role:
                yield char, part.name, part.role, bounds(part.curves), targets.pop(key)


def mlp_fit(train, seed=1991):
    """CPU comparison: predict independent part-box offsets using two tanh layers."""
    rng = np.random.default_rng(seed)
    x = np.array([features(box, role) for _, _, role, box, _ in train])
    y = np.array([(target - box) / 10 for _, _, _, box, target in train])
    weights = [
        rng.normal(0, 0.21, (i, j)) for i, j in ((x.shape[1], 18), (18, 12), (12, 4))
    ]
    biases = [np.zeros(w.shape[1]) for w in weights]
    for _ in range(620):
        h = np.tanh(x @ weights[0] + biases[0])
        j = np.tanh(h @ weights[1] + biases[1])
        d3 = (j @ weights[2] + biases[2] - y) / len(x)
        d2 = (d3 @ weights[2].T) * (1 - j**2)
        d1 = (d2 @ weights[1].T) * (1 - h**2)
        for u, (activation, delta) in enumerate(
            zip((x, h, j), (d1, d2, d3), strict=True)
        ):
            weights[u] -= 0.07 * (activation.T @ delta + 0.013 * weights[u])
            biases[u] -= 0.07 * delta.sum(0)

    def model(box, role):
        h = np.tanh(features(box, role) @ weights[0] + biases[0])
        j = np.tanh(h @ weights[1] + biases[1])
        return box + np.clip(10 * (j @ weights[2] + biases[2]), -7.5, 7.5)

    return model


def cross_validate(ref, hand, out):
    all_examples = list(examples(hand, COMPOSED))
    cases = []
    for c in COMPOSED:
        fit = Hand(ref, excluded={c})
        assert c not in fit.train
        neural = mlp_fit([e for e in all_examples if e[0] != c])
        for _, part, role, box, target in examples(hand, (c,)):
            for method, predicted in (
                ("rule", box),
                ("ridge", fit.layout.predict(part, role, box)),
                ("coordinate-MLP", neural(box, role)),
            ):
                cases.append(
                    {
                        "character": c,
                        "component": part,
                        "role": role,
                        "method": method,
                        "mean_edge_error": float(np.abs(predicted - target).mean()),
                        "worst_edge_error": float(np.abs(predicted - target).max()),
                        "width_error": float(
                            abs((predicted[2] - predicted[0]) - (target[2] - target[0]))
                        ),
                        "height_error": float(
                            abs((predicted[3] - predicted[1]) - (target[3] - target[1]))
                        ),
                    }
                )
    export_csv(out / "transfer-validation.csv", cases)


def original(root, out, hand, prior):
    path = root / "runs/phase3.0/sources"
    if not (path / "22.jpg").is_file() or not (path / "manifest.json").is_file():
        return
    record = read_json(path / "manifest.json")["pages"]["22"]["polygons"][0]
    xy = np.asarray(record["polygon"])
    box = (*np.floor(xy.min(0) - 5), *np.ceil(xy.max(0) + 5))
    with Image.open(path / "22.jpg") as photo:
        ink = ImageOps.exif_transpose(photo).convert("RGB").crop(box)
    ink.thumbnail((1310, 210))
    same = record["text"]
    views = [
        ("Previous stable hand", prior(same)),
        ("Authored and transferred", document(hand, same, uniform=True)),
    ]
    frame = union([doc for _, doc in views])
    montage(
        [("JaWildText / held original page 22", ink)]
        + [(label, raster(doc, 0.72, frame=frame)) for label, doc in views],
        out / "original.png",
    )


def historical(out, hand, path):
    with Image.open(path) as original:
        paper = original.convert("RGB")
    text = "お手紙をありがとう。\n近くで会えますか。\nいつでもどうぞ。"
    letter = raster(document(hand, text, direction="vertical"), 0.63)
    paper.thumbnail((700, letter.height), Image.Resampling.LANCZOS)
    montage(
        [
            ("Natsume Soseki / original letter", paper),
            ("New vertical sample", letter),
        ],
        out / "historical.png",
        side_by_side=True,
    )


def movement_stats(doc):
    sequences = [
        [np.asarray(doc["glyphs"][i]["strokes"][j]["cubics"]) for i, j in seq]
        for seq in doc["pen_sequences"]
    ]
    seams = [
        float(np.linalg.norm(p[-1, -1] - q[0, 0]))
        for seq in sequences
        for p, q in pairwise(seq)
    ]
    gaps = [
        float(np.linalg.norm(a[-1][-1, -1] - b[0][0, 0]))
        for a, b in pairwise(sequences)
    ]
    return {
        "pen_contacts": len(sequences),
        "interglyph_bridges": sum(
            s["inter_glyph"] for g in doc["glyphs"] for s in g["strokes"]
        ),
        "largest_join_gap": max(seams, default=0),
        "average_pen_up_distance": float(np.mean(gaps)) if gaps else 0.0,
    }


def render_inventory(hand, out):
    for name, chars in (
        ("hiragana", BASIC),
        ("kana-variants", "".join(VOICED) + "".join(SMALL)),
        ("kanji", CORE),
        ("repeat", REPEATS),
    ):
        text = chars if name == "repeat" else rows(chars, 10)
        doc = document(hand, text, policy="separate" if name == "repeat" else "context")
        png(raster(doc, 0.92), out / f"{name}.png")


def run(root, out, *, ocr, ndl, historical_image=None, confirmation=False):
    assets = root / "runs/natural-hand/assets"
    acquire(assets, ocr or ndl)
    recordings, video = source_frames(root)
    commands, measures = [], []
    with Reference(root / "data/kanjivg.zip") as ref:
        hand, before = Hand(ref), Book(ref, recordings, video)
        writer = Writer(
            ref, assets, read_json(root / "docs/natural-hand-results/model.json")
        )
        strength = read_json(root / "docs/mature-hand-results/settings.json")["effort"]

        def prior(text):
            old = before.make(text, effort=strength)
            place_in_cells(
                old, writer.make(text, method="font", amount=0), preserve_extent=True
            )
            for g in old["glyphs"]:
                for s in g["strokes"]:
                    s["width"] = [3.75] * 4
            return old

        if not confirmation:
            render_inventory(hand, out)
            cross_validate(ref, hand, out)
            stroke_sheet(hand, out)
        else:
            for name, text in CONFIRMATION.items():
                variants = [
                    ("previous", prior(text)),
                    ("rules", document(hand, text, mode="rules", uniform=True)),
                    ("learned", document(hand, text, uniform=True)),
                ]
                frame = render_stack(out, name, variants)
                for method, page in variants:
                    key = f"{name}-{method}"
                    png(raster(page, 0.72, frame=frame), out / f"{key}.png")
                    commands.append((key, text, False))
                    measures.append(
                        {
                            "case": name,
                            "method": method,
                            **structure(page),
                            "coverage": page["coverage"],
                        }
                    )
            export_csv(out / "confirmation-documents.csv", measures)
            if ocr or ndl:
                export_csv(
                    out / "confirmation.csv",
                    recognition(commands, out, assets, ndl=ndl),
                )
            return

        transfer = rows(UNKNOWN, 8)
        render_stack(
            out,
            "unseen",
            [
                (title, document(hand, transfer, mode=mode, uniform=True))
                for title, mode in (
                    ("Kaisho reference structure", "reference"),
                    ("Authored strokes, rule placement", "rules"),
                    ("Authored strokes, learned placement", "learned"),
                )
            ],
        )
        export_csv(
            out / "unseen.csv",
            [
                {
                    "character": c,
                    "method": mode,
                    "source": (g := hand.glyph(c, mode)).source,
                    "authored_parts": sum(p.authored for p in g.parts),
                    "strokes": len(g.curves),
                    "parts": "/".join(p.name for p in g.parts),
                }
                for c in UNKNOWN
                for mode in ("rules", "learned")
            ],
        )

        for case, text in TEXTS.items():
            baseline = document(
                hand, text, mode="reference", policy="separate", uniform=True
            )
            previous = prior(text)
            rule = document(hand, text, mode="rules", uniform=True)
            new = document(hand, text, uniform=True)
            separate = document(hand, text, policy="separate", uniform=True)
            items = [
                ("reference", baseline),
                ("previous", previous),
                ("rule", rule),
                ("separate", separate),
                ("learned", new),
            ]
            frame = union([doc for _, doc in items])
            pics = {}
            for name, doc in items:
                key = f"{case}-{name}"
                pics[name] = raster(doc, 0.72, frame=frame)
                png(pics[name], out / f"{key}.png")
                measures.append(
                    {
                        "case": case,
                        "method": name,
                        **structure(doc),
                        "variant_running": sum(
                            g.get("variant") == "running" for g in doc["glyphs"]
                        ),
                        "coverage": dict(Counter(g["source"] for g in doc["glyphs"])),
                    }
                )
                if (
                    name in {"reference", "previous", "learned"}
                    or (case.startswith("held-") and name == "rule")
                    or (case == "kana" and name == "separate")
                ):
                    commands.append((key, text, False))
            montage(
                [
                    ("Kaisho / KanjiVG", pics["reference"]),
                    ("Previous method", pics["previous"]),
                    ("Authored, learned components", pics["learned"]),
                ],
                out / f"{case}.png",
            )
            if case == "daily":
                ink = document(hand, text)
                png(raster(ink, 0.86), out / "daily-ink.png")
                png(raster(ink, 0.86, centerlines=True), out / "daily-center.png")
                vector(out, "daily", ink)
            print(case, new["coverage"], flush=True)

        link_text = "ははへ。\nこれはへやのかぎです。\nきのう、さきにかえりました。"
        separate = document(hand, link_text, policy="separate", uniform=True)
        context = document(hand, link_text, uniform=True)
        links = document(hand, link_text, links=True)
        frame = render_stack(
            out,
            "context",
            [
                ("Separate glyph variants", separate),
                ("Context-dependent glyph variants", context),
                ("Optional pen-down transitions (thin joins)", links),
            ],
        )
        png(
            raster(links, 0.72, centerlines=True, frame=frame),
            out / "context-center.png",
        )
        vector(out, "context", links)
        for name, doc in (
            ("separate", separate),
            ("context", context),
            ("connected", links),
        ):
            measures.append(
                {
                    "case": "context",
                    "method": name,
                    **structure(doc),
                    "variant_running": sum(
                        g["variant"] == "running" for g in doc["glyphs"]
                    ),
                    "coverage": doc["coverage"],
                }
            )
            png(raster(doc, 0.72, frame=frame), out / f"context-{name}.png")
            commands.append((f"context-{name}", link_text, False))
        export_csv(
            out / "context-metrics.csv",
            [
                {"method": name, **movement_stats(doc)}
                for name, doc in (
                    ("separate", separate),
                    ("context", context),
                    ("connected", links),
                )
            ],
        )
        original(root, out, hand, prior)
        if historical_image is not None:
            historical(out, hand, historical_image)
        vertical = document(
            hand,
            "春の便り\n川の近くで会いましょう。\nお手紙をありがとう。",
            direction="vertical",
        )
        png(raster(vertical, 0.80), out / "vertical.png")
    export_csv(out / "documents.csv", measures)
    if ocr or ndl:
        tesseract = recognition(commands, out, assets, ndl=False)
        export_csv(out / "tesseract.csv", tesseract)
        words = [
            item
            for item in commands
            if item[0].startswith(("daily-", "kana-", "held-", "context-"))
            and not item[0].endswith(("-reference", "-separate", "-rule"))
        ]
        if ndl:
            tesseract += [
                r
                for r in recognition(words, out, assets, ndl=True)
                if r["recognizer"] == "NDLOCR-Lite"
            ]
        export_csv(out / "recognition.csv", tesseract)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--ocr", action="store_true")
    args.add_argument("--ndl", action="store_true")
    args.add_argument("--output", type=Path, default=Path("runs/designed-hand"))
    args.add_argument("--historical-image", type=Path)
    args.add_argument("--confirmation-only", action="store_true")
    options = args.parse_args()
    run(
        Path.cwd(),
        options.output,
        ocr=options.ocr,
        ndl=options.ndl,
        historical_image=options.historical_image,
        confirmation=options.confirmation_only,
    )


if __name__ == "__main__":
    main()
