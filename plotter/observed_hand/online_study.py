"""Evaluate expanded online sources, independent placement, and direct stroke generation."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ..data import Reference, read_json
from ..natural_hand.assets import acquire as acquire_fonts
from ..natural_hand.experiment import montage
from ..natural_hand.generate import Writer
from ..natural_hand.render import png, raster
from ..rhythm.experiment import recognition, union
from ..rhythm.layout import compose as prior_layout
from ..stroke_evaluate import export_csv
from .composition import Composer, load_corpora
from .corpus import WRITERS
from .engine import Engine
from .expanded import VIDEO_SOURCE
from .study import SCENARIOS, flat_width, pen_quality, vector

HELD_TEXT = {
    "held-note": (
        "午後の西口で、青いノートを開いた。\n風が強く、紙を押さえながら予定を書いた。",
        "horizontal",
    ),
    "held-letter": (
        "美咲さんへ\nきのうの写真をありがとう。\n23日、A館の入口で会いましょう。",
        "horizontal",
    ),
    "held-column": (
        "夏の手紙\n海の色が朝と夕方で変わる。\n「また来よう」と、砂の上に書いた。",
        "vertical",
    ),
}
EXAMPLES = SCENARIOS | HELD_TEXT
MEASURED = frozenset({"Tegaki", "StrokeLOD", "UJI"})
STRUCTURE = frozenset({"symbol", "KanjiVG fallback"})
DERIVED_PART = frozenset(
    {
        "Katakana from Tegaki",
        "Katakana from StrokeLOD",
        f"Katakana from {VIDEO_SOURCE}",
        "Recorded components",
    }
)


def summarize(case, document):
    count = Counter(g["source"] for g in document["glyphs"])
    captures = [g["sample_id"] for g in document["glyphs"] if g["source"] in MEASURED]
    return {
        "case": case,
        "style": document["style"],
        "mode": document["method"],
        "direct_capture": sum(count[k] for k in MEASURED),
        "kana_with_marks": count["StrokeLOD + marks"],
        "video_reconstruction": count[VIDEO_SOURCE],
        "components": sum(count[k] for k in DERIVED_PART),
        "measured_component_strokes": sum(
            s.get("movement_donor") is not None
            for g in document["glyphs"]
            for s in g["strokes"]
        ),
        "transformer": count["Stroke Transformer"],
        "tomoe": count["Tomoe"],
        "structural_fallback": sum(count[k] for k in STRUCTURE),
        "old_shape_fallback": count["Prior glyph fallback"],
        "latin_partner": document.get("latin_partner", ""),
        "capture_variants": len(set(captures)),
        **pen_quality(document),
    }


def ordered_scores(extended, composer, neural, old_model):
    output = []
    writers = {v: k for k, v in WRITERS.items()}
    for sample in extended:
        if sample.split != "test" or sample.source not in {"Tegaki", "StrokeLOD"}:
            continue
        writer = sample.writer
        target = sample.paths
        choices = composer.candidates(
            sample.character, writer or WRITERS["native"], "dictionary"
        )
        methods = {"ranked capture": choices[0].paths}
        if neural:
            methods["Stroke Transformer"] = neural.predict(sample.character, writer)
        if old_model and writer:
            methods["prior GRU"] = old_model.predict(sample.character, writer)[0]
        if writer:
            parts, donors = composer.parts.compose(sample.character, writer)
            if donors:
                methods["held character components"] = parts
        for method, paths in methods.items():
            predicted = tuple(paths) if paths is not None else ()
            count = len(predicted)
            errors = []
            for p, q in zip(predicted, target):
                u = p[-1] - p[0]
                v = q[-1] - q[0]
                scale = np.linalg.norm(u) * np.linalg.norm(v)
                if scale > 1e-9:
                    errors.append(
                        float(np.degrees(np.arccos(np.clip((u @ v) / scale, -1, 1))))
                    )
            output.append(
                {
                    "capture": sample.sample_id,
                    "source": sample.source,
                    "character": sample.character,
                    "style": writers.get(writer, "anonymous"),
                    "mode": method,
                    "expected_count": len(target),
                    "generated_count": count,
                    "matches": int(count == len(target)),
                    "ordered_angle_mean": float(np.mean(errors))
                    if errors and count == len(target)
                    else None,
                    "direction_reversals": sum(e > 100 for e in errors)
                    if count == len(target)
                    else None,
                }
            )
    return output


def comparison_panel(out, name, trials, *, vertical=False):
    frame = union([d for _, d in trials])
    output = [(title, raster(doc, 0.70, frame=frame)) for title, doc in trials]
    montage(output, out / name, side_by_side=vertical)


def source_panels(root, out, composer, writer, rhythm):
    manifest = root / "runs/phase3.0/sources/manifest.json"
    if not manifest.is_file():
        return
    pages = read_json(manifest)["pages"]
    for page in ("22", "61"):
        source = manifest.parent / f"{page}.jpg"
        if not source.is_file():
            continue
        label = pages[page]["polygons"][0]
        text, orientation = label["text"], label["direction"]
        first = prior_layout(
            writer.make(text, direction=orientation), rhythm, "balanced"
        )
        second = composer.page(text, writer, rhythm, direction=orientation)
        coords = np.asarray(label["polygon"])
        bounds = (*np.floor(coords.min(0) - 4), *np.ceil(coords.max(0) + 4))
        with Image.open(source) as full:
            image = ImageOps.exif_transpose(full).convert("RGB").crop(bounds)
        vertical = orientation == "vertical"
        image.thumbnail((1500, 940))
        frame = union([first, second])
        montage(
            [
                ("JaWildText held manuscript", image),
                ("Existing generation", raster(flat_width(first), 0.70, frame=frame)),
                (
                    "Recorded and reconstructed shapes",
                    raster(second, 0.70, frame=frame),
                ),
            ],
            out / f"manuscript-{orientation}.png",
            side_by_side=vertical,
        )


def video_panel(out, captures):
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile

    from . import video as sources

    names = {s.character: s for s in captures}
    sheet = Image.new("RGB", (3 * 292, 3 * 239), "#f0f3f1")
    draw = ImageDraw.Draw(sheet)
    with (
        ZipFile(out / "sources/kanjialive-video.zip") as archive,
        TemporaryDirectory() as directory,
    ):
        import cv2

        file = Path(directory) / "preview.mp4"
        for row, char in enumerate("字春電"):
            target = names.get(char)
            stem = target.sample_id if target else {"春": "haru"}[char]
            file.write_bytes(archive.read(f"kanji-animations/{stem}_00.mp4"))
            cap = cv2.VideoCapture(str(file))
            last, frames = None, []
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                last = Image.fromarray(image[:, :, ::-1]).resize((202, 202))
                frames.append(last)
            cap.release()
            index = max(0, (len(frames) * 2) // 3)
            y = row * 239
            if last:
                sheet.paste(frames[index], (35, y + 27))
                sheet.paste(last, (327, y + 27))
            canvas = Image.new("RGB", (202, 202), "white")
            d = ImageDraw.Draw(canvas)
            if target:
                for p in target.paths:
                    xy = p * (202 / sources.SIZE)
                    d.line([tuple(q) for q in xy], fill="#284c73", width=2)
                    x1, y1 = xy[0]
                    d.ellipse((x1 - 2, y1 - 2, x1 + 2, y1 + 2), fill="#a33e42")
            else:
                d.text((36, 96), "Rejected reconstruction", fill="#463637")
            sheet.paste(canvas, (619, y + 27))
            for col, name in enumerate(
                (
                    f"U+{ord(char):04X} / intermediate frame",
                    "Final video ink",
                    "Estimated paths / red starts",
                )
            ):
                draw.text((col * 292 + 25, y + 8), name, fill="#243e39")
    png(sheet, out / "video-audit-preview.png")


def run(root, ocr=False, ndl=False, train=False, no_model=False):
    old, records, video, latin = load_corpora(root)
    out = root / "runs/online-composition"
    assets = root / "runs/natural-hand/assets"
    acquire_fonts(assets, ocr or ndl)
    rhythm = read_json(root / "docs/paragraph-rhythm-results/rhythm-model.json")
    neural = old_model = None
    if not no_model:
        from .direct import load as old_gru
        from .transformer import fit
        from .transformer import load as load_transformer

        weight = out / "transformer.pt"
        neural = (
            fit(records, weight)
            if train or not weight.is_file()
            else load_transformer(weight)
        )
        gru = root / "runs/observed-hand/direct.pt"
        old_model = old_gru(gru) if gru.is_file() else None
    quality, ocr_tasks = [], []
    with Reference(root / "data/kanjivg.zip") as ref:
        writer = Writer(
            ref, assets, read_json(root / "docs/natural-hand-results/model.json")
        )
        upgraded = Composer(records, ref, video, latin, neural)
        previous = Engine(old, ref, fallback=writer)
        for case, (text, direction) in EXAMPLES.items():
            base = flat_width(
                prior_layout(writer.make(text, direction=direction), rhythm, "balanced")
            )
            base["method"] = "prior-rhythm"
            prior = previous.document(text, method="guarded", direction=direction)
            result = upgraded.page(text, writer, rhythm, direction=direction)
            optical = upgraded.page(
                text, writer, rhythm, direction=direction, mode="optical"
            )
            comparisons = [
                ("current", base),
                ("guarded", prior),
                ("expanded", result),
                ("optical", optical),
            ]
            if neural and case in {"observed-line", "kana", "complex"}:
                n = upgraded.page(
                    text, writer, rhythm, direction=direction, mode="transformer"
                )
                comparisons.append(("transformer", n))
                if case == "kana":
                    comparison_panel(
                        out,
                        "neural-comparison.png",
                        [
                            ("Ranked recorded samples", result),
                            ("Stroke Transformer", n),
                        ],
                    )
            frame = union([d for _, d in comparisons])
            images = {}
            for name, doc in comparisons:
                key = f"{case}-{name}"
                im = raster(doc, 0.70, frame=frame)
                images[name] = im
                png(im, out / f"{key}.png")
                quality.append(summarize(case, doc))
                if case in {
                    *HELD_TEXT,
                    "observed-line",
                    "letter",
                    "kana",
                    "complex",
                    "mixed",
                    "vertical",
                }:
                    ocr_tasks.append((key, text, direction == "vertical"))
            montage(
                [
                    ("Existing generator + rhythm", images["current"]),
                    ("First recorded generator, guarded fallback", images["guarded"]),
                    ("Expanded pen sources in independent layout", images["expanded"]),
                ],
                out / f"{case}-comparison.png",
                side_by_side=direction == "vertical",
            )
            if case in {"observed-line", "mixed", "vertical"}:
                vector(out, f"{case}-expanded", result)
            if case == "kana":
                montage(
                    [
                        ("Expanded shapes with optical spacing", images["optical"]),
                        ("Same shapes in independent layout", images["expanded"]),
                    ],
                    out / "layout-ablation.png",
                )
            print(case, result["coverage"], flush=True)
        styles = [
            upgraded.page(
                SCENARIOS["observed-line"][0]
                + "\n初めて漢字を練習する。北の旅を思い出した。",
                writer,
                rhythm,
                style=s,
            )
            for s in WRITERS
        ]
        frame = union(styles)
        for target, center in (("writer-styles.png", False), ("centerlines.png", True)):
            montage(
                [
                    (
                        f"Tegaki {d['style']} when recorded",
                        raster(d, 0.70, frame=frame, centerlines=center),
                    )
                    for d in styles
                ],
                out / target,
            )
        source_panels(root, out, upgraded, writer, rhythm)
        export_csv(
            out / "held-pen.csv", ordered_scores(records, upgraded, neural, old_model)
        )
    video_panel(out, video)
    export_csv(out / "documents.csv", quality)
    if ocr or ndl:
        scores = recognition(ocr_tasks, out, assets, ndl=False)
        export_csv(out / "recognition-tesseract.csv", scores)
        if ndl:
            subset = [
                t
                for t in ocr_tasks
                if t[0].rsplit("-", 1)[0]
                in {"observed-line", "kana", "complex", "mixed", *HELD_TEXT}
                and t[0].endswith(("-current", "-expanded"))
            ]
            scores += [
                s
                for s in recognition(subset, out, assets, ndl=True)
                if s["recognizer"] == "NDLOCR-Lite"
            ]
        export_csv(out / "recognition.csv", scores)


def cell_trial(root, ocr=False, ndl=False):
    _, records, video, latin = load_corpora(root)
    out = root / "runs/online-composition"
    assets = root / "runs/natural-hand/assets"
    acquire_fonts(assets, ocr or ndl)
    rhythm = read_json(root / "docs/paragraph-rhythm-results/rhythm-model.json")
    tasks, measurements = [], []
    with Reference(root / "data/kanjivg.zip") as ref:
        writer = Writer(
            ref, assets, read_json(root / "docs/natural-hand-results/model.json")
        )
        composer = Composer(records, ref, video, latin)
        for name in ("mixed", "kana", "held-letter", "held-column"):
            text, direction = EXAMPLES[name]
            docs = [
                composer.page(text, writer, rhythm, mode=m, direction=direction)
                for m in ("expanded", "cells")
            ]
            frame = union(docs)
            images = []
            for key, doc in zip(("tight", "room"), docs, strict=True):
                label = f"cell-{name}-{key}"
                im = raster(doc, 0.70, frame=frame)
                png(im, out / f"{label}.png")
                images.append((key, im))
                measurements.append(summarize(name, doc))
                tasks.append((label, text, direction == "vertical"))
            montage(
                images, out / f"cell-{name}.png", side_by_side=direction == "vertical"
            )
    export_csv(out / "cell-documents.csv", measurements)
    if ocr or ndl:
        scores = recognition(tasks, out, assets, ndl=False)
        if ndl:
            subset = [
                t
                for t in tasks
                if t[0].startswith(("cell-mixed-", "cell-held-letter-"))
            ]
            scores += [
                r
                for r in recognition(subset, out, assets, ndl=True)
                if r["recognizer"] == "NDLOCR-Lite"
            ]
        export_csv(out / "cell-recognition.csv", scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ocr", action="store_true")
    p.add_argument("--ndl", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--no-model", action="store_true")
    p.add_argument("--cell-trial", action="store_true")
    args = p.parse_args()
    if args.cell_trial:
        cell_trial(Path.cwd(), ocr=args.ocr, ndl=args.ndl)
    else:
        run(
            Path.cwd(),
            ocr=args.ocr,
            ndl=args.ndl,
            train=args.train,
            no_model=args.no_model,
        )


if __name__ == "__main__":
    main()
