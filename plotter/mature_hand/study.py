"""Compare a stable writing style, shared habits, and constrained refinement."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..data import Reference, read_json, write_json
from ..geometry import arc_samples
from ..natural_hand.assets import acquire as acquire_fonts
from ..natural_hand.experiment import montage
from ..natural_hand.generate import Writer, outlines
from ..natural_hand.render import png, raster
from ..observed_hand.composition import place_in_cells
from ..observed_hand.engine import Candidate
from ..observed_hand.study import flat_width, pen_quality, vector
from ..rhythm.experiment import recognition, union
from ..rhythm.layout import compose as previous_layout
from ..stroke_evaluate import export_csv
from .evaluate import (
    group_counts,
    habit_examples,
    held_cases,
    loose_smooth,
    threshold_study,
)
from .motor import inspect
from .style import STYLE_WRITER, Book, Page, source_frames

TARGET = (
    "ありがとうございました。\n"
    "いつもお世話になっております。\n"
    "またお会いできることを楽しみにしています。\n"
    "これからもよろしくお願いします。"
)
SCENARIOS = {
    "requested": TARGET,
    "kana": "あさはもうすぐです。\nまどをあけて、ゆっくりそとをみます。",
    "letter": "関さんへ\nいつもお世話になっております。\n先日は、お手紙をありがとうございました。\nまたお会いできることを楽しみにしています。",
    "memo": "本を返しに行きます。\n夕方までには家に帰ります。\n何かあったら連絡してください。",
    "held-rain": "雨が上がったので、駅まで歩きました。\n本を返してから、夕方に家へ帰ります。",
    "held-window": "春の風が入るように、部屋の窓を少し開けました。\n近くまで来たら、お知らせください。",
    "held-meeting": "週末は家で本を読みました。\n次に会うとき、気に入った話を聞いてください。",
}
LAYOUT_CONFIRMATION = {
    "layout-target": TARGET,
    "layout-note": "朝のうちに郵便を出してきます。\n玄関のかぎは机の上に置きました。",
    "layout-thanks": "お借りした本をお返しします。\nおかげで楽しい時間を過ごせました。",
    "layout-kana": "おちゃがはいりました。\nさめないうちに、どうぞ。",
}
GLYPHS = "近旅漢温習北一二三水見大森練初安女駅金のろくしりあす"
GESTURES = (
    ("horizontal", "一二三金漢温"),
    ("vertical", "近練北森日"),
    ("left-sweep", "水旅大漢女"),
    ("right-sweep", "水大近木旅"),
    ("corner", "近己安習練"),
    ("hook", "水小北近初"),
    ("arc", "習女森ろの"),
    ("loop", "回留名輪園のすあめぬるむゅ"),
)
NAMES = {
    "raw": "First pen captures",
    "base": "Stable observed glyph",
    "habits": "Shared pen habits",
    "mature": "Constrained trajectory optimization",
    "varied": "Limited sample-derived variation",
}


def frame_images(cases):
    frame = union([d for _, d in cases])
    return [(n, raster(d, 0.72, frame=frame)) for n, d in cases]


def draw_habits(out, book, effort):
    image = Image.new("RGB", (924, 8 * 133 + 40), "#f0f3f1")
    label = ImageDraw.Draw(image)
    text_font = ImageFont.load_default(size=16)
    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    jp = ImageFont.truetype(str(font_path), 27) if font_path.is_file() else text_font
    label.text(
        (22, 12),
        "Gray  observed base      Blue  shared habits      Green  optimized      Red  start",
        font=text_font,
        fill="#243e39",
    )
    shown = []
    for row, (kind, characters) in enumerate(GESTURES):
        top = 39 + row * 133
        label.text((22, top + 8), kind, font=text_font, fill="#243e39")
        available = []
        for c in characters:
            a, _ = book.shape(c, "base", effort)
            h, _ = book.shape(c, "habits", effort)
            b, _ = book.shape(c, "mature", effort)
            found = [
                (p, q, r)
                for p, q, r in zip(a, h, b, strict=True)
                if inspect(p).kind == kind
            ]
            if found:
                available.append((c, *found[0]))
            if len(available) >= 3:
                break
        for col, (c, a, h, b) in enumerate(available):
            shown.append(c)
            cell = Image.new("RGB", (244, 114), "white")
            draw = ImageDraw.Draw(cell)
            bounds = np.concatenate((a, h, b))
            lo, hi = bounds.min(0), bounds.max(0)
            extent = np.maximum(hi - lo, 0.01)
            factor = min(148 / extent[0], 79 / extent[1])
            for p, color in ((a, "#bac0c1"), (h, "#426caf"), (b, "#265955")):
                xy = (p - (lo + hi) / 2) * factor + [140, 57]
                draw.line(
                    [tuple(pt) for pt in xy],
                    fill=color,
                    width=3 if color == "#bac0c1" else 2,
                )
            p0 = (b[0] - (lo + hi) / 2) * factor + [140, 57]
            draw.ellipse((p0[0] - 2, p0[1] - 2, p0[0] + 2, p0[1] + 2), fill="#aa4548")
            draw.text(
                (10, 35),
                c if font_path.is_file() else f"{ord(c):04X}",
                font=jp,
                fill="#263e39",
            )
            image.paste(cell, (150 + 253 * col, top))
        if not available:
            label.text(
                (158, top + 8),
                "No closed trace in this display set. No closed-loop habit was fitted.",
                font=text_font,
                fill="#243e39",
            )
    png(image, out / "habits.png")
    return shown


def repeat_trials(out, book, effort):
    cases, rows = [], []
    for char in ("の", "近"):
        text = "\n".join([" ".join([char] * 5)] * 4)
        for amount, label in ((0.0, "Zero variation"), (0.28, "Observed variation")):
            d = book.make(
                text, stage="varied", effort=effort, variation=amount, seed=407
            )
            repeat = book.make(
                text, stage="varied", effort=effort, variation=amount, seed=1041
            )
            forms, donors = [], []
            for g in d["glyphs"]:
                line = np.concatenate(
                    [arc_samples(np.asarray(s["cubics"]), 31) for s in g["strokes"]]
                )
                forms.append(line - line.mean(0))
                donors.append(g["direct"].get("variation_sample"))
            forms = np.asarray(forms)
            spread = np.linalg.norm(forms - forms[0], axis=-1).mean(axis=1)
            distinct = []
            for shape in forms:
                if not any(
                    np.allclose(shape, prev, atol=0.001, rtol=0) for prev in distinct
                ):
                    distinct.append(shape)
            rows.append(
                {
                    "character": char,
                    "variation": amount,
                    "copies": len(forms),
                    "centered_shapes": len(distinct),
                    "mean_deviation_from_first": float(np.mean(spread)),
                    "worst_mean_deviation": float(np.max(spread)),
                    "alternate_captures": len(set(donors) - {None}),
                    "same_paths_at_different_seed": d["glyphs"] == repeat["glyphs"],
                }
            )
            cases.append((f"U+{ord(char):04X} / {label}", d))
    frame = union([d for _, d in cases])
    rendered = [(name, raster(d, 0.66, frame=frame)) for name, d in cases]
    montage(rendered[:2], out / "repeat-kana.png", side_by_side=True)
    montage(rendered[2:], out / "repeat-kanji.png", side_by_side=True)
    export_csv(out / "repeat.csv", rows)


def component_trials(out, book, effort):
    text = "化 妄 忘 想 神"
    montage(
        frame_images(
            [
                (NAMES[stage], book.make(text, stage=stage, effort=effort))
                for stage in ("base", "habits", "mature")
            ]
        ),
        out / "components.png",
    )
    export_csv(
        out / "components.csv",
        [
            {
                "axis": "x" if axis == 0 else "y",
                "position": "first" if side == 0 else "second",
                "component": name,
                "relative_span": share,
                "gap": gap,
            }
            for (axis, side, name), (share, gap) in sorted(
                book.components.targets.items()
            )
        ],
    )


class Held(Page):
    methods = ("raw",)

    def __init__(self, book, recordings, writer):
        super().__init__(book, 0.0, 0.0, 101)
        self.records = {
            s.character: s
            for s in recordings
            if s.writer == writer and s.split == "test"
        }

    def candidates(self, char, writer, method):
        from ..observed_hand.corpus import normalize

        s = self.records[char]
        return [Candidate(normalize(s.paths), s.sample_id, s.source, s.writer, 0.0)]

    def glyph(self, char, candidate, method, writer, rng):
        return candidate.paths, candidate.source, [None] * len(candidate.paths), None


class Blur(Page):
    methods = ("habits",)

    def glyph(self, char, candidate, method, writer, rng):
        paths, _, donors, audit = super().glyph(char, candidate, method, writer, rng)
        return loose_smooth(paths), candidate.source, donors, audit


def controls(out, book, writer, rhythm, records, effort, reference_image=None):
    text = "駅の近くへ。水を飲んでから、旅に出よう。"
    crowded = book.make(text, effort=effort)
    for glyph in crowded["glyphs"]:
        first = np.asarray(glyph["strokes"][0]["cubics"])[0, 0, 0]
        for stroke in glyph["strokes"]:
            points = np.asarray(stroke["cubics"])
            points[..., 0] -= first * 0.16
            stroke["cubics"] = points.tolist()
    comparisons = [
        (
            "Current production geometry",
            flat_width(previous_layout(writer.make(text), rhythm, "balanced")),
        ),
        (
            "Unconstrained smoothing control",
            Blur(book, 0, 0, 101).document(text, method="habits"),
        ),
        ("Crowding stress control / synthetic, speed unknown", crowded),
        ("Zero-variation mature style", book.make(text, effort=effort)),
    ]
    control_images = frame_images(comparisons)
    control_images.insert(0, ("Klee One outline font", outlines(text, writer)))
    montage(control_images, out / "controls.png")
    text = "近水漢練習金駅旅"
    loop = [
        (
            "Recorded native pen samples / isolated characters",
            Held(book, records, STYLE_WRITER).document(text, method="raw"),
        ),
        (
            "Recorded Japanese learner samples / skill unrated",
            Held(book, records, "japanese-learner1").document(text, method="raw"),
        ),
        ("Mature zero variation", book.make(text, effort=effort)),
    ]
    montage(frame_images(loop), out / "real-pen-controls.png")
    if reference_image is not None and reference_image.is_file():
        with Image.open(reference_image) as raw:
            image = raw.convert("RGB")
        own = book.make(
            "近ごろはいかがお過ごしですか。\nいつもありがとうございます。\nまたお会いできる日を楽しみにしています。",
            effort=effort,
            direction="vertical",
        )
        drawn = raster(own, 0.64)
        image.thumbnail((620, drawn.height), Image.Resampling.LANCZOS)
        montage(
            [
                ("Historical handwritten reference", image),
                ("Generated modern letter", drawn),
            ],
            out / "skilled-reference.png",
            side_by_side=True,
        )


def manuscript(root, out, book, writer, rhythm, effort):
    data = root / "runs/phase3.0/sources"
    p = data / "22.jpg"
    if not p.is_file() or not (data / "manifest.json").is_file():
        return
    line = read_json(data / "manifest.json")["pages"]["22"]["polygons"][0]
    xy = np.asarray(line["polygon"])
    box = (*np.floor(xy.min(0) - 5), *np.ceil(xy.max(0) + 5))
    with Image.open(p) as original:
        crop = ImageOps.exif_transpose(original).convert("RGB").crop(box)
    crop.thumbnail((1460, 270))
    script = line["text"]
    pair = [
        (
            "Existing geometry and rhythm",
            flat_width(previous_layout(writer.make(script), rhythm, "balanced")),
        ),
        ("New zero-variation style", book.make(script, effort=effort)),
    ]
    montage(
        [("Held JaWildText manuscript / same transcript", crop), *frame_images(pair)],
        out / "manuscript.png",
    )


def confirm_layout(out, book, previous, assets, effort, *, ndl):
    tasks = []
    for key, script in LAYOUT_CONFIRMATION.items():
        optical = book.make(script, effort=effort)
        shared = deepcopy(optical)
        place_in_cells(
            shared, previous.make(script, method="font", amount=0), preserve_extent=True
        )
        frames = frame_images([("Optical spacing", optical), ("Shared cells", shared)])
        for suffix, (_, image) in zip(("optical", "cells"), frames, strict=True):
            path = f"{key}-{suffix}"
            png(image, out / f"{path}.png")
            tasks.append((path, script, False))
        montage(frames, out / f"{key}.png")
        if key == "layout-target":
            vector(out, "zero-style-cells", shared)
            png(
                raster(shared, 0.72, centerlines=True, frame=union([optical, shared])),
                out / "zero-style-cells-center.png",
            )
    export_csv(
        out / "layout-confirmation.csv", recognition(tasks, out, assets, ndl=ndl)
    )


def run(root, *, ocr=False, ndl=False, reference_image=None):
    out = root / "runs/mature-hand"
    assets = root / "runs/natural-hand/assets"
    records, video = source_frames(root)
    acquire_fonts(assets, ocr or ndl)
    rhythm = read_json(root / "docs/paragraph-rhythm-results/rhythm-model.json")
    outputs, tasks, variants = [], [], []
    with Reference(root / "data/kanjivg.zip") as reference:
        book = Book(reference, records, video)
        previous = Writer(
            reference, assets, read_json(root / "docs/natural-hand-results/model.json")
        )
        trials, effort = threshold_study(book, records)
        print("selected effort", effort, flush=True)
        write_json(out / "settings.json", {"effort": effort})
        export_csv(out / "effort.csv", trials)
        export_csv(out / "held-pen.csv", held_cases(book, records, effort))
        export_csv(out / "corpus.csv", group_counts(records))

        for case, text in SCENARIOS.items():
            anchor = previous_layout(previous.make(text), rhythm, "balanced")
            before = flat_width(anchor)
            online = book.composer.page(text, previous, rhythm, mode="expanded")
            d = {
                s: book.make(text, stage=s, effort=effort)
                for s in ("base", "habits", "mature")
            }
            cases = [("current", before), ("online", online), *d.items()]
            if case == "kana" or case.startswith("held-"):
                cells = deepcopy(d["mature"])
                place_in_cells(
                    cells,
                    previous.make(text, method="font", amount=0),
                    preserve_extent=True,
                )
                cases.append(("cells", cells))
            mounted = frame_images(cases)
            for (name, doc), (_, image) in zip(cases, mounted, strict=True):
                key = f"{case}-{name}"
                png(image, out / f"{key}.png")
                counts = Counter(g["source"] for g in doc["glyphs"])
                outputs.append(
                    {
                        "document": case,
                        "stage": name,
                        "cov_logged": dict(counts),
                        "optimized_solves": sum(
                            (g.get("direct") or {}).get("iterations", 0)
                            for g in doc["glyphs"]
                        ),
                        "component_adjustments": sum(
                            bool((g.get("direct") or {}).get("component_fit"))
                            for g in doc["glyphs"]
                        ),
                        **pen_quality(doc),
                    }
                )
                tasks.append((key, text, False))
            if case == "requested":
                png(mounted[-1][1], out / "zero-style.png")
                vector(out, "zero-style", d["mature"])
            display = [
                ("Current production geometry", mounted[0][1]),
                ("Previous online composition", mounted[1][1]),
                ("Mature style / zero variation", mounted[4][1]),
            ]
            montage(display, out / f"{case}-comparison.png")
            if "cells" in dict(cases):
                montage(
                    [
                        ("Mature style / optical spacing", mounted[4][1]),
                        ("Same drawn glyphs / shared cells", mounted[5][1]),
                    ],
                    out / f"{case}-layout.png",
                )
            print(case, d["mature"]["coverage"], flush=True)

        body = "ありがとうございました。\nまた近くでお会いしましょう。"
        stages = [
            (
                label,
                book.make(
                    body,
                    stage=stage,
                    effort=effort,
                    variation=0.28 if stage == "varied" else 0.0,
                ),
            )
            for stage, label in NAMES.items()
        ]
        montage(frame_images(stages), out / "stages.png")
        glyphs = draw_habits(out, book, effort)
        export_csv(
            out / "habits.csv", habit_examples(book, GLYPHS + "".join(glyphs), effort)
        )
        write_json(
            out / "habit-profile.json",
            {
                k: {
                    "count": v.examples,
                    "direction_degrees": float(np.degrees(v.direction)),
                    "movement": v.path.round(6).tolist(),
                }
                for k, v in book.habits.values.items()
            },
        )
        repeat_trials(out, book, effort)
        component_trials(out, book, effort)
        controls(out, book, previous, rhythm, records, effort, reference_image)
        manuscript(root, out, book, previous, rhythm, effort)
        for char in dict.fromkeys("".join(SCENARIOS.values())):
            if char.isspace():
                continue
            glyph = book.lookup(char)
            variants.append(
                {
                    "character": char,
                    "first_capture": glyph.raw.sample_id,
                    "selected_medoid": glyph.base.sample_id,
                    "source": glyph.base.source,
                    "compatible_alternates": len(glyph.candidates),
                    "relative_size": glyph.size,
                }
            )
        export_csv(out / "glyph-selection.csv", variants)
        if ocr or ndl:
            confirm_layout(out, book, previous, assets, effort, ndl=ndl)
    export_csv(out / "documents.csv", outputs)
    if ocr or ndl:
        scores = recognition(tasks, out, assets, ndl=False)
        export_csv(out / "recognition-tesseract.csv", scores)
        if ndl:
            subset = [
                t
                for t in tasks
                if t[0].rsplit("-", 1)[1] in {"mature", "online", "cells"}
                and t[0].startswith(("requested-", "kana-", "held-"))
            ]
            scores += [
                r
                for r in recognition(subset, out, assets, ndl=True)
                if r["recognizer"] == "NDLOCR-Lite"
            ]
        export_csv(out / "recognition.csv", scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ocr", action="store_true")
    p.add_argument("--ndl", action="store_true")
    p.add_argument("--reference-image", type=Path)
    a = p.parse_args()
    run(Path.cwd(), ocr=a.ocr, ndl=a.ndl, reference_image=a.reference_image)


if __name__ == "__main__":
    main()
