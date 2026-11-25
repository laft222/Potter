"""Rebuild the natural Japanese handwriting demonstration and quality audit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

from ..data import Reference, atomic_bytes, digest, read_json, write_json
from ..phase2.data import read_pack
from ..stroke_evaluate import export_csv
from .assets import acquire
from .evaluate import (
    cer,
    distributions,
    recognize_ndl,
    recognize_tesseract,
    repeat_variation,
    structure,
)
from .generate import METHODS, STYLES, Writer, outlines
from .learn import train
from .marks_audit import compare_marks
from .render import png, raster, svg

SHORT = "春のノート：4月12日、午後3時に\nカフェで会いましょう。"
LONG = (
    "朝の公園を抜けると、風が少し冷たかった。\n"
    "駅前のカフェで温かいコーヒーを1杯頼み、\n"
    "ノートに今日の予定を3つ書き出した。\n"
    "帰り道にはパンを買おう。それから、\n"
    "窓より遠い空の色を、ゆっくり眺めよう。"
)
VERTICAL = "春の便り\n窓を開けると、風が通った。\n「ありがとう」と小さく書く。\nノートには春の色が残る。"
REPEATS = "春 春 春 春 春 春\nの の の の の の\nラ ラ ラ ラ ラ ラ"
AUDIT_TWO = "夕方のバスは6時です。\n切符を2枚、お願いします。"


def montage(pairs, path, *, side_by_side=False):
    if side_by_side:
        width = sum(im.width + 18 for _, im in pairs) + 18
        height = max(im.height for _, im in pairs) + 60
    else:
        width = max(im.width for _, im in pairs) + 36
        height = sum(im.height + 48 for _, im in pairs) + 12
    sheet = Image.new("RGB", (width, height), "#f0f3f1")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    x, y = 18, 10
    for label, im in pairs:
        draw.text((x, y + 5), label, font=font, fill="#243e39")
        sheet.paste(im, (x, y + 31))
        if side_by_side:
            x += im.width + 18
        else:
            y += im.height + 48
    png(sheet, path)


def save(out, name, document, *, full=False):
    image = raster(document, 0.83)
    png(image, out / f"{name}.png")
    if full:
        write_json(out / f"{name}.json", document)
        atomic_bytes(out / f"{name}.svg", svg(document).encode())
        atomic_bytes(
            out / f"{name}-center.svg", svg(document, centerlines=True).encode()
        )
    return image


def run(root, *, ocr=False, ndl=False, quick=False):
    out = root / "runs/natural-hand"
    assets = out / "assets"
    acquire(assets, ocr)
    corpus = root / "runs/phase2.9/fit.json.gz"
    with Reference(root / "data/kanjivg.zip") as reference:
        model_file = out / "model.json"
        if model_file.is_file():
            model = read_json(model_file)
        else:
            model = train(corpus, reference)
            write_json(model_file, model)
        writer = Writer(
            reference,
            assets,
            model,
            read_json(root / "docs/teacher-retraining-results/generation-profile.json"),
        )
        scores = []
        tasks = []
        pairs = []
        for method in METHODS:
            doc = writer.make(SHORT, method=method)
            pairs.append((method, save(out, f"compare-{method}", doc)))
            scores.append(
                {"case": "short", "method": method, "style": "clear", **structure(doc)}
            )
            tasks.append((f"compare-{method}", SHORT, False))
        font = outlines(SHORT, writer)
        png(font, out / "compare-original-font.png")
        pairs.insert(
            1,
            (
                "Klee One outline / visual control",
                font.resize((round(font.width * 0.87), round(font.height * 0.87))),
            ),
        )
        tasks.append(("compare-original-font", SHORT, False))
        montage(pairs, out / "methods.png")
        collection = []
        for style in STYLES:
            doc = writer.make(SHORT, style)
            collection.append((style, save(out, f"style-{style}", doc, full=True)))
            scores.append(
                {
                    "case": "short",
                    "method": "hierarchy",
                    "style": style,
                    **structure(doc),
                }
            )
            if style != "clear":
                tasks.append((f"style-{style}", SHORT, False))
        montage(collection, out / "styles.png")
        if not quick:
            for case, script, style, direction in [
                ("long", LONG, "clear", "horizontal"),
                ("vertical", VERTICAL, "round", "vertical"),
                ("repeats", REPEATS, "brisk", "horizontal"),
                ("audit-two", AUDIT_TWO, "clear", "horizontal"),
            ]:
                doc = writer.make(script, style, direction=direction)
                save(out, case, doc, full=case != "audit-two")
                scores.append(
                    {
                        "case": case,
                        "method": "hierarchy",
                        "style": style,
                        **structure(doc),
                    }
                )
                if case != "repeats":
                    tasks.append((case, script, direction == "vertical"))
            png(
                raster(writer.make(SHORT, "clear"), 0.83, centerlines=True),
                out / "centerlines.png",
            )
            for method in ("prior", "font", "neural"):
                name = f"long-{method}"
                save(out, name, writer.make(LONG, method=method))
                tasks.append((name, LONG, False))
            export_csv(out / "marks.csv", compare_marks(writer))
            repetitions = [
                r
                for style in STYLES
                for method in ("font", "hierarchy")
                for r in repeat_variation(writer.make(REPEATS, style, method))
            ]
            export_csv(out / "repeats.csv", repetitions)
            for page in ("22", "63"):
                source = root / "runs/phase3.0/pages" / page
                line = read_json(source / "ocr.json")["lines"][0]
                with Image.open(source / "working.png") as image:
                    raw = image.crop(line["box"])
                    png(raw, out / f"manuscript-{page}.png")
                tasks.append((f"manuscript-{page}", line["text"], False))
            sampled = read_pack(root / "runs/phase3.0/query.json.gz")["test"]
            export_csv(
                out / "distributions.csv", distributions(writer, sampled, METHODS)
            )
        export_csv(out / "structure.csv", scores)
    if ocr or ndl:

        def recognition(item):
            name, script, vertical = item
            path = out / f"{name}.png"
            image_hash = digest(path)
            direction = "vertical" if vertical else "horizontal"
            found = {}
            for tag, enabled in (("Tesseract", ocr), ("NDLOCR-Lite", ndl)):
                if not enabled:
                    continue
                cache = (
                    out / "recognition-cache" / f"{tag}-{direction}-{image_hash}.json"
                )
                if cache.is_file():
                    found[tag] = read_json(cache)["transcript"]
                    continue
                if tag == "Tesseract":
                    result = recognize_tesseract(path, assets, vertical)
                else:
                    with Image.open(path) as image:
                        result = recognize_ndl(image)
                found[tag] = result
                write_json(cache, {"transcript": result})
            return [
                {
                    "case": name,
                    "image_sha256": image_hash,
                    "recognizer": tag,
                    "direction": "vertical" if vertical else "horizontal",
                    "expected": script.replace("\n", ""),
                    "observed": result.replace("\n", ""),
                    "cer": cer(script, result),
                    "cer_without_punctuation": cer(script, result, punctuation=False),
                    "cer_wrong_label_control": cer(
                        SHORT if script != SHORT else AUDIT_TWO, result
                    ),
                }
                for tag, result in found.items()
            ]

        with ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="evaluate-ocr"
        ) as pool:
            export_csv(
                out / "recognition.csv",
                [r for rows in pool.map(recognition, tasks) for r in rows],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr", action="store_true")
    parser.add_argument("--ndl", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    run(Path.cwd(), ocr=args.ocr, ndl=args.ndl, quick=args.quick)
    print(f"Finished in {perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
