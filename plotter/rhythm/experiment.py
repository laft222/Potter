"""Evaluate manuscript rhythm, architectural alternatives, and whole-page rendering."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..data import Reference, atomic_bytes, digest, read_json, write_json
from ..natural_hand.assets import acquire
from ..natural_hand.evaluate import (
    cer,
    recognize_ndl,
    recognize_tesseract,
    repeat_variation,
    structure,
)
from ..natural_hand.experiment import LONG, REPEATS, VERTICAL, montage
from ..natural_hand.generate import ALIASES, STYLES, SYMBOLS, Writer, outlines
from ..natural_hand.render import bounds, png, raster, svg
from ..stroke_evaluate import export_csv
from .corpus import observations, signals
from .layout import EM, compose, points
from .model import FIELDS, MODELS, compare, fit, generate, relation, residual

LETTER = (
    "佐藤さんへ\n"
    "先日は、春の写真を送ってくださり\n"
    "ありがとうございました。\n"
    "4月12日、午後3時に駅前のカフェで\n"
    "お会いできるのを楽しみにしています。\n"
    "花の便りが届くころに。　　美咲"
)
MIXED = "明日のメモ：A案は3ページ。\nAIの資料とノートを持って、B室へ。"
NOTO = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def run_model(rows):
    model = {"profiles": {}, "selection": {}}
    scores = []
    relations = []
    for axis, name in enumerate(("horizontal", "vertical")):
        sets = {
            fold: [r for r in rows if r["split"] == fold and r["direction"] == name]
            for fold in ("train", "validation", "test")
        }
        if not sets["train"]:
            raise ValueError(f"No {name} training pages")
        profile = fit(sets["train"])
        model["profiles"][name] = profile
        for fold in ("validation", "test"):
            actual = [residual(r, profile) for r in sets[fold]]
            if not actual:
                continue
            for mode in ("observed", *MODELS, "shuffle", "excess"):
                repetitions = []
                coefficients = []
                for seed in range(6):
                    ss = np.random.default_rng(37105 + axis + seed * 105)
                    if mode == "observed":
                        values = actual
                    elif mode == "shuffle":
                        values = [q[ss.permutation(len(q))] for q in actual]
                    elif mode == "excess":
                        values = [
                            3.5 * generate(len(q), "ar", profile, ss) for q in actual
                        ]
                    else:
                        values = [generate(len(q), mode, profile, ss) for q in actual]
                    repetitions.append(compare(actual, values, profile["scale"]))
                    coefficients.append([relation(values, lag) for lag in range(4)])
                scores.append(
                    {
                        "direction": name,
                        "fold": fold,
                        "mode": mode,
                        "lines": len(actual),
                        "seeds": len(repetitions),
                        **{
                            key: float(np.mean([r[key] for r in repetitions]))
                            for key in repetitions[0]
                        },
                        "objective_sd": float(
                            np.std([r["objective"] for r in repetitions])
                        ),
                    }
                )
                for lag, matrix in enumerate(np.mean(coefficients, axis=0)):
                    for i, f in enumerate(FIELDS):
                        for j, g in enumerate(FIELDS):
                            relations.append(
                                {
                                    "direction": name,
                                    "fold": fold,
                                    "mode": mode,
                                    "lag": lag,
                                    "from": f,
                                    "to": g,
                                    "correlation": float(matrix[i, j]),
                                }
                            )
        trials = [
            r
            for r in scores
            if r["direction"] == name
            and r["fold"] == "validation"
            and r["mode"] in MODELS
        ]
        model["selection"][name] = (
            min(trials, key=lambda r: r["objective"])["mode"] if trials else "ar"
        )
    return model, scores, relations


def observed_pages(rows):
    data = []
    for split in ("train", "validation", "test"):
        for direction in ("horizontal", "vertical"):
            group = [
                r for r in rows if r["split"] == split and r["direction"] == direction
            ]
            if group:
                data.append(
                    {
                        "split": split,
                        "direction": direction,
                        "pages": len({r["page"] for r in group}),
                        "writers": len({r["writer"] for r in group}),
                        "lines": len(group),
                        "characters": sum(len(r["text"]) for r in group),
                        "line_slope_mean": float(np.mean([r["slope"] for r in group])),
                        "line_slope_sd": float(np.std([r["slope"] for r in group])),
                        "indent_sd": float(np.std([r["indent"] for r in group])),
                        "pitch_median": float(
                            np.median(
                                [r["pitch"] for r in group if r["pitch"] is not None]
                            )
                        ),
                    }
                )
    return data


def document_signals(doc):
    across = defaultdict(list)
    axis = int(doc["direction"] == "vertical")
    for glyph in doc["glyphs"]:
        across[glyph["line"]].append(
            points([np.asarray(s["cubics"]) for s in glyph["strokes"]])
        )
    return [signals(p, axis, EM) for p in across.values()]


def measure_doc(doc):
    observed = document_signals(doc)
    seq = [p for p, _, _ in observed]
    merged = np.concatenate(seq)
    slopes = [v for _, v, _ in observed]
    pitches = np.diff([v for _, _, v in observed])
    stats = {}
    for i, k in enumerate(FIELDS):
        v = merged[:, i]
        stats |= {
            f"{k}_q10": float(np.quantile(v, 0.10)),
            f"{k}_q50": float(np.quantile(v, 0.50)),
            f"{k}_q90": float(np.quantile(v, 0.90)),
        }
    for k, v in zip(FIELDS, np.diag(relation(seq, 1)), strict=True):
        stats[f"lag1_{k}"] = float(v)
    return stats | {
        "slopes": len(slopes),
        "line_slope_sd": float(np.std(slopes)),
        "pitch_sd_em": float(np.std(pitches)) if len(pitches) else None,
        **structure(doc),
    }


def save(out, name, doc, frame, *, vector=False):
    image = raster(doc, 0.70, frame=frame)
    png(image, out / f"{name}.png")
    if vector:
        write_json(out / f"{name}.json", doc)
        atomic_bytes(out / f"{name}.svg", svg(doc).encode())
        atomic_bytes(out / f"{name}-center.svg", svg(doc, centerlines=True).encode())
    return image


def union(documents):
    boxes = np.asarray([bounds(d) for d in documents])
    return boxes[:, 0].min(0), boxes[:, 1].max(0)


def standard_raster(text):
    f = ImageFont.truetype(str(NOTO), 77, index=0)
    lines = text.splitlines()
    image = Image.new(
        "RGB", (max(map(len, lines)) * 74 + 28, 112 * len(lines) + 24), "white"
    )
    d = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        for j, c in enumerate(line):
            d.text((16 + j * 73, 10 + i * 112), c, font=f, fill="#181c22")
    return image


def manuscript_controls(root, out):
    sources = root / "runs/phase3.0/sources"
    pages = read_json(sources / "manifest.json")["pages"]
    for page, direction, count in (("22", "horizontal", 3), ("61", "vertical", 5)):
        lines = [
            p["polygon"] for p in pages[page]["polygons"] if p["direction"] == direction
        ]
        xy = np.concatenate(lines[:count])
        top_left = np.floor(xy.min(axis=0) - 12).astype(int)
        bottom_right = np.ceil(xy.max(axis=0) + 12).astype(int)
        with Image.open(sources / f"{page}.jpg") as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        top_left = np.maximum(top_left, 0)
        bottom_right = np.minimum(bottom_right, image.size)
        crop = image.crop((*top_left, *bottom_right))
        crop.thumbnail((1200, 1000), Image.Resampling.LANCZOS)
        png(crop, out / f"manuscript-{direction}.png")


def build_gallery(root, out, model, observed):
    original_model = read_json(root / "docs/natural-hand-results/model.json")
    assets = root / "runs/natural-hand/assets"
    acquire(assets)
    metrics = []
    tasks = []
    repetitions = []
    with Reference(root / "data/kanjivg.zip") as reference:
        writer = Writer(reference, assets, original_model)
        for name, script, style, direction in [
            ("letter", LETTER, "clear", "horizontal"),
            ("long", LONG, "clear", "horizontal"),
            ("vertical", VERTICAL, "round", "vertical"),
            ("mixed", MIXED, "brisk", "horizontal"),
            ("repeat", REPEATS, "round", "horizontal"),
        ]:
            base = writer.make(script, style, direction=direction)
            full = compose(base, model, "balanced")
            expressive = compose(base, model, "full")
            frame = union([base, full, expressive])
            renders = {}
            for method, doc in (
                ("current", base),
                ("expressive", expressive),
                ("balanced", full),
            ):
                renders[method] = save(
                    out, f"{name}-{method}", doc, frame, vector=method == "balanced"
                )
                metrics.append(
                    {
                        "case": name,
                        "style": style,
                        "direction": direction,
                        "method": method,
                        **measure_doc(doc),
                    }
                )
                if name in {"letter", "vertical", "mixed"}:
                    tasks.append((f"{name}-{method}", script, direction == "vertical"))
                if name == "repeat":
                    repetitions.extend(
                        row | {"layout": method} for row in repeat_variation(doc)
                    )
            montage(
                [
                    ("Current", renders["current"]),
                    ("Balanced rhythm", renders["balanced"]),
                ],
                out / f"{name}-comparison.png",
                side_by_side=direction == "vertical",
            )
            if name == "mixed":
                montage(
                    [(method, image) for method, image in renders.items()],
                    out / "mixed-iteration.png",
                )
        prototype = writer.make(LETTER, "clear")
        versions = [
            ("Current", prototype),
            ("Initial optical spacing", compose(prototype, model, "compact")),
            ("Adjusted optical spacing", compose(prototype, model, "full")),
            ("Protected mixed-script spacing", compose(prototype, model, "balanced")),
        ]
        frame = union([doc for _, doc in versions])
        montage(
            [(label, raster(doc, 0.70, frame=frame)) for label, doc in versions],
            out / "iteration.png",
        )
        base = writer.make(MIXED, "clear")
        stages = [("current", base)] + [
            (s, compose(base, model, s))
            for s in ("tilt", "size", "spacing", "balanced")
        ]
        frame = union([d for _, d in stages])
        montage(
            [(s, raster(d, 0.70, frame=frame)) for s, d in stages], out / "stages.png"
        )
        shape = []
        for style in STYLES:
            base = writer.make(MIXED, style)
            full = compose(base, model, "balanced")
            shape.extend([(f"{style} / Current", base), (f"{style} / Rhythm", full)])
        frame = union([d for _, d in shape])
        montage(
            [(s, raster(d, 0.70, frame=frame)) for s, d in shape], out / "styles.png"
        )
        uniform, excess = [
            compose(stages[0][1], model, s) for s in ("uniform", "excess")
        ]
        frame = union([uniform, excess, stages[-1][1]])
        control = [
            ("Uniform layout", raster(uniform, 0.70, frame=frame)),
            ("Rhythm", raster(stages[-1][1], 0.70, frame=frame)),
            ("Excess deformation", raster(excess, 0.70, frame=frame)),
        ]
        if NOTO.is_file():
            control.insert(0, ("Noto Sans CJK / font raster", standard_raster(MIXED)))
        control.insert(1, ("Klee One / font raster", outlines(MIXED, writer)))
        montage(control, out / "controls.png")
        for method, doc in (
            ("current", stages[0][1]),
            ("uniform", uniform),
            ("balanced", stages[-1][1]),
            ("excess", excess),
        ):
            metrics.append(
                {
                    "case": "control",
                    "style": "clear",
                    "direction": "horizontal",
                    "method": method,
                    **measure_doc(doc),
                }
            )
        png(
            raster(stages[-1][1], 0.70, centerlines=True, frame=frame),
            out / "centerlines.png",
        )
        matched = visible_tests(writer, reference, observed, model)
        export_csv(out / "visible-test.csv", matched)
    export_csv(out / "documents.csv", metrics)
    export_csv(out / "repeats.csv", repetitions)
    return tasks


def font_signals(text, font, axis):
    clouds = []
    for i, c in enumerate(text):
        image = Image.new("L", (120, 120))
        ImageDraw.Draw(image).text((13, 8), c, font=font, fill=255)
        yy, xx = np.nonzero(np.asarray(image) > 127)
        p = np.column_stack((xx, yy)).astype(float)
        if len(p) < 4:
            return None
        if axis:
            p -= p.mean(0)
        p[:, axis] += i * 94.0
        clouds.append(p)
    return signals(clouds, axis, EM)[0]


def visible_tests(writer, reference, observed, model):
    import unicodedata

    rows = []
    catalog = []
    for direction in ("horizontal", "vertical"):
        group = [
            r for r in observed if r["direction"] == direction and r["split"] == "test"
        ]
        pages = defaultdict(list)
        for row in group:
            pages[row["page"]].append(row)
        for page in pages.values():
            candidates = []
            for row in page:
                text = row["text"].translate(ALIASES)
                mask = [
                    c in SYMBOLS or reference.has(unicodedata.normalize("NFKC", c))
                    for c in text
                ]
                valid = np.flatnonzero(np.diff(np.r_[False, mask, False]))
                if len(valid):
                    left, right = max(
                        zip(valid[::2], valid[1::2], strict=True),
                        key=lambda x: x[1] - x[0],
                    )
                    if right - left >= 7:
                        candidates.append(
                            (row, text[left:right], int(left), int(right))
                        )
            catalog.extend(
                candidates
                if direction == "vertical"
                else sorted(candidates, key=lambda k: -(k[3] - k[2]))[:1]
            )
    for direction in ("horizontal", "vertical"):
        comparisons = defaultdict(lambda: ([], []))
        for row, text, lo, hi in [c for c in catalog if c[0]["direction"] == direction]:
            axis = int(direction == "vertical")
            profile = model["profiles"][direction]
            truth = residual(
                {"text": text, "values": row["values"][lo:hi]}, profile, clipped=False
            )
            base = writer.make(text, "clear", direction=direction)
            for method in (
                "current",
                "uniform",
                "compact",
                "full",
                "balanced",
                "excess",
                "klee",
                "noto",
            ):
                if method in {"klee", "noto"}:
                    if method == "noto" and not NOTO.is_file():
                        continue
                    path = (
                        NOTO if method == "noto" else writer.fonts["clear"].config.font
                    )
                    generated = font_signals(
                        text, ImageFont.truetype(str(path), 77), axis
                    )
                    if generated is None:
                        continue
                else:
                    generated = document_signals(compose(base, model, method))[0][0]
                query = residual(
                    {"text": text, "values": generated}, profile, clipped=False
                )
                a, b = comparisons[method]
                a.append(truth)
                b.append(query)
        for name, (a, b) in comparisons.items():
            if a:
                rows.append(
                    {
                        "direction": direction,
                        "method": name,
                        "lines": len(a),
                        "characters": sum(map(len, a)),
                        **compare(a, b, model["profiles"][direction]["scale"]),
                    }
                )
    return rows


def recognition(tasks, out, assets, *, ndl):
    def score(task):
        name, text, vertical = task
        path = out / f"{name}.png"
        image_hash = digest(path)
        direction = "vertical" if vertical else "horizontal"
        all_ = {}
        for label in ("Tesseract", "NDLOCR-Lite") if ndl else ("Tesseract",):
            cache = out / "recognition-cache" / f"{label}-{direction}-{image_hash}.json"
            if cache.is_file():
                all_[label] = read_json(cache)["text"]
                continue
            if label == "Tesseract":
                output = recognize_tesseract(path, assets, vertical)
            else:
                with Image.open(path) as im:
                    output = recognize_ndl(im)
            write_json(cache, {"text": output})
            all_[label] = output
        return [
            {
                "case": name,
                "recognizer": r,
                "cer": cer(text, s),
                "cer_without_punctuation": cer(text, s, punctuation=False),
                "hypothesis": s.strip().replace("\n", "|"),
                "image_sha256": digest(path),
            }
            for r, s in all_.items()
        ]

    with ThreadPoolExecutor(max_workers=2) as pool:
        return [r for group in pool.map(score, tasks) for r in group]


def run(root, workers, ocr=False, ndl=False):
    out = root / "runs/paragraph-rhythm"
    rows = observations(root, out, workers)
    export_csv(out / "corpus.csv", observed_pages(rows))
    file = out / "rhythm-model.json"
    model, scores, relations = run_model(rows)
    write_json(file, model)
    export_csv(out / "models.csv", scores)
    export_csv(out / "correlations.csv", relations)
    print("Selection", model["selection"], flush=True)
    tasks = build_gallery(root, out, model, rows)
    manuscript_controls(root, out)
    if ocr or ndl:
        assets = root / "runs/natural-hand/assets"
        acquire(assets, True)
        export_csv(out / "recognition.csv", recognition(tasks, out, assets, ndl=ndl))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ocr", action="store_true")
    p.add_argument("--ndl", action="store_true")
    args = p.parse_args()
    run(Path.cwd(), args.workers, args.ocr, args.ndl)


if __name__ == "__main__":
    main()
