"""Generate and compare document-shaped alternatives to font deformation."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ..data import Reference, atomic_bytes, read_json, write_json
from ..geometry import arc_samples
from ..natural_hand.assets import acquire as acquire_fonts
from ..natural_hand.evaluate import structure
from ..natural_hand.experiment import LONG, montage
from ..natural_hand.generate import Writer, outlines
from ..natural_hand.render import png, raster, svg
from ..rhythm.experiment import recognition, union
from ..rhythm.layout import compose
from ..stroke_evaluate import export_csv
from .corpus import MEASURED, WRITERS, acquire, load, normalize
from .engine import WIDTH, Engine, smooth_curve

SCENARIOS = {
    "observed-line": ("駅の近くへ。水を飲んでから、旅に出よう。", "horizontal"),
    "letter": (
        "安田さんへ\n先日は、旅の話を聞かせてくださり\nありがとうございました。\n駅の近くで、またお会いしましょう。\nまだ北は寒いそうです。お元気で。",
        "horizontal",
    ),
    "long": (LONG, "horizontal"),
    "kana": (
        "あめがやんで、くもがながれていく。\nゆっくりあるいて、ひとやすみしよう。",
        "horizontal",
    ),
    "complex": (
        "漢字の練習。電気、議事録、機械。\n感想や訪問の記録を書き残す。",
        "horizontal",
    ),
    "vertical": (
        "旅の便り\n駅の近くで水を飲んだ。\n「また春に」と小さく書く。\n北の空はよく晴れていた。",
        "vertical",
    ),
    "mixed": ("明日のメモ：A案は3ページ。\nAIの資料を持って、B室へ。", "horizontal"),
    "repeat": ("駅 駅 駅 駅 駅 駅\nの の の の の の\n練 練 練 練 練 練", "horizontal"),
}
REFERENCE_TEXT = "駅近水旅漢練習感"


def flat_width(doc):
    output = deepcopy(doc)
    for g in output["glyphs"]:
        for stroke in g["strokes"]:
            stroke["width"] = [WIDTH] * 4
    return output


def pen_quality(doc):
    statistics = structure(doc)
    fraction = []
    stationary = 0
    for g in doc["glyphs"]:
        for s in g["strokes"]:
            p = arc_samples(np.asarray(s["cubics"]), 36)
            d = np.diff(p, axis=0)
            n = np.linalg.norm(d, axis=1)
            stationary += float(n.sum()) < 0.25
            u = d / np.maximum(n[:, None], 1e-8)
            turn = np.arccos(np.clip((u[:-1] * u[1:]).sum(axis=1), -1, 1))
            fraction.extend(turn > 1.57)
    return statistics | {
        "turn_fraction_over_90deg": float(np.mean(fraction)),
        "nearly_stationary_strokes": stationary,
    }


def measure(name, doc):
    total = len(doc["glyphs"])
    sources = Counter(g["source"] for g in doc["glyphs"])
    trajectories = [s for g in doc["glyphs"] for s in g["strokes"]]
    identifiers = [g["sample_id"] for g in doc["glyphs"] if g.get("sample_id")]
    return {
        "case": name,
        "style": doc["style"],
        "method": doc["method"],
        "measured_glyphs": sum(sources[v] for v in MEASURED),
        "measured_with_added_marks": sources["StrokeLOD + marks"],
        "model_glyphs": sources["direct GRU"],
        "credited_templates": sources["Tomoe"],
        "structural_fallback_glyphs": sources["KanjiVG fallback"] + sources["symbol"],
        "prior_glyph_fallback": sources["Prior glyph fallback"],
        "moved_strokes": sum(bool(s.get("movement_donor")) for s in trajectories),
        "selected_capture_variants": len(set(identifiers)),
        "known_writer_share": sum(
            g.get("source_writer") == WRITERS.get(doc["style"])
            for g in doc["glyphs"]
            if g.get("source_writer")
        )
        / total,
        **pen_quality(doc),
    }


def save(out, name, doc, frame):
    image = raster(doc, 0.70, frame=frame)
    png(image, out / f"{name}.png")
    return image


def vector(out, name, doc):
    write_json(out / f"{name}.json", doc)
    for prefix, centerlines in (("", False), ("-center", True)):
        atomic_bytes(
            out / f"{name}{prefix}.svg", svg(doc, centerlines=centerlines).encode()
        )


def from_capture(base, records, style):
    """Place held individual recordings in known cells for an ink control."""
    doc = deepcopy(base)
    doc["method"] = "held-recordings"
    lookup = {
        s.character: s
        for s in records
        if s.split == "test" and s.writer == WRITERS[style]
    }
    for g in doc["glyphs"]:
        s = lookup[g["character"]]
        old = np.concatenate(
            [np.asarray(p["cubics"]).reshape(-1, 2) for p in g["strokes"]]
        )
        center = (old.min(0) + old.max(0)) / 2
        g["strokes"] = [
            {
                "order": i + 1,
                "id": f"stroke-{i + 1}",
                "cubics": (smooth_curve(p * 80.0) + center).tolist(),
                "width": [WIDTH] * 4,
            }
            for i, p in enumerate(normalize(s.paths))
        ]
        g.update(
            source="Tegaki test capture", source_writer=s.writer, sample_id=s.sample_id
        )
    return doc


def held_scores(engine, records):
    """Keep acquisition splits intact and measure topology on the held session."""
    output = []
    for row in records:
        if row.source != "Tegaki" or row.split != "test":
            continue
        style = next(k for k, v in WRITERS.items() if v == row.writer)
        for method in ("dictionary", "motion", "hybrid", "direct"):
            if method == "direct" and not engine.direct:
                continue
            glyph = engine.document(row.character, style=style, method=method)[
                "glyphs"
            ][0]
            predicted = glyph["strokes"]
            measured = row.paths
            correct = len(predicted) == len(measured)
            angle_delta = []
            for p, q in zip(predicted, measured):
                c = np.asarray(p["cubics"])
                up, uq = c[-1, -1] - c[0, 0], q[-1] - q[0]
                denom = np.linalg.norm(up) * np.linalg.norm(uq)
                if denom > 1e-8:
                    angle_delta.append(
                        np.degrees(np.arccos(np.clip(up @ uq / denom, -1, 1)))
                    )
            output.append(
                {
                    "sample": row.sample_id,
                    "character": row.character,
                    "style": style,
                    "method": method,
                    "expected_strokes": len(measured),
                    "predicted_strokes": len(predicted),
                    "count_match": int(correct),
                    "mean_indexed_angular_error": float(np.mean(angle_delta))
                    if correct and angle_delta
                    else None,
                    "model_used": glyph["source"] == "direct GRU",
                    "output_eos": (glyph["direct"] or {}).get("eos"),
                }
            )
    return output


def direct_example(out, engine):
    text, direction = SCENARIOS["observed-line"]
    actual = engine.document(text, direction=direction)
    predicted = engine.document(text, method="direct", direction=direction)
    frame = union([actual, predicted])
    montage(
        [
            ("Recorded dictionary", raster(actual, 0.70, frame=frame)),
            (
                "Direct coordinate GRU for trained characters",
                raster(predicted, 0.70, frame=frame),
            ),
        ],
        out / "direct-line-comparison.png",
    )
    write_json(out / "direct-line-coverage.json", predicted["coverage"])


def real_page(root, out, engine, writer):
    """Compare to a held actual line from the earlier manuscript experiment."""
    source = root / "runs/phase3.0/sources"
    if not (source / "22.jpg").is_file() or not (source / "manifest.json").is_file():
        return
    label = read_json(source / "manifest.json")["pages"]["22"]["polygons"][0]
    points = np.array(label["polygon"])
    rect = [
        *np.floor(points.min(0) - 7).astype(int),
        *np.ceil(points.max(0) + 7).astype(int),
    ]
    with Image.open(source / "22.jpg") as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB").crop(rect)
    image.thumbnail((1580, 380), Image.Resampling.LANCZOS)
    text = label["text"]
    a, b = flat_width(writer.make(text)), engine.document(text, method="hybrid")
    frame = union([a, b])
    montage(
        [
            ("JaWildText p22 / held handwriting image", image),
            ("Existing generator", raster(a, 0.70, frame=frame)),
            ("Observed samples + movement transfer", raster(b, 0.70, frame=frame)),
        ],
        out / "held-manuscript.png",
    )


def build(root, *, include_ocr=False, ndl=False, epochs=110, retrain=False):
    out = root / "runs/observed-hand"
    source = out / "sources"
    acquire(source)
    records = load(source, root / "docs/observed-hand-results/strokelod-xy.json")
    assets = root / "runs/natural-hand/assets"
    acquire_fonts(assets, include_ocr or ndl)
    original = read_json(root / "docs/natural-hand-results/model.json")
    rhythm = read_json(root / "docs/paragraph-rhythm-results/rhythm-model.json")
    model = None
    if epochs:
        from .direct import load as load_model
        from .direct import train

        file = out / "direct.pt"
        model = (
            train(records, file, epochs)
            if retrain or not file.is_file()
            else load_model(file)
        )
    counts = Counter((s.source, s.split, s.writer or "") for s in records)
    export_csv(
        out / "corpus.csv",
        [
            {
                "source": src,
                "split": fold,
                "writer": writer,
                "captures": count,
                "characters": len(
                    {
                        s.character
                        for s in records
                        if s.source == src
                        and s.split == fold
                        and (s.writer or "") == writer
                    }
                ),
            }
            for (src, fold, writer), count in sorted(counts.items())
        ],
    )
    report, tasks = [], []
    with Reference(root / "data/kanjivg.zip") as reference:
        engine = Engine(records, reference, model)
        writer = Writer(reference, assets, original)
        for name, (text, direction) in SCENARIOS.items():
            previous = writer.make(text, direction=direction)
            base = flat_width(previous)
            plus = flat_width(compose(previous, rhythm, "balanced"))
            plus["method"] = "prior rhythm"
            a, b, h = [
                engine.document(text, method=m, direction=direction)
                for m in ("dictionary", "motion", "hybrid")
            ]
            frame = union([base, plus, a, b, h])
            for key, doc in [
                ("current", base),
                ("prior-rhythm", plus),
                ("dictionary", a),
                ("motion", b),
                ("hybrid", h),
            ]:
                save(out, f"{name}-{key}", doc, frame)
                report.append(measure(name, doc) | {"variant": key})
                if name in {
                    "letter",
                    "kana",
                    "vertical",
                    "mixed",
                    "complex",
                    "observed-line",
                }:
                    tasks.append((f"{name}-{key}", text, direction == "vertical"))
            montage(
                [
                    (
                        "Existing glyph model + paragraph rhythm",
                        raster(plus, 0.70, frame=frame),
                    ),
                    ("Recorded dictionary", raster(a, 0.70, frame=frame)),
                    (
                        "Recorded dictionary + selective pen movement transfer",
                        raster(h, 0.70, frame=frame),
                    ),
                ],
                out / f"{name}-comparison.png",
                side_by_side=direction == "vertical",
            )
            if name in {"letter", "vertical", "observed-line", "mixed"}:
                vector(out, f"{name}-hybrid", h)
        text, _ = SCENARIOS["observed-line"]
        text += "\n初めて漢字を練習する。北の旅で感じたことを書く。"
        a, b = [
            engine.document(text, style=style, method="hybrid") for style in WRITERS
        ]
        frame = union([a, b])
        montage(
            [
                ("Tegaki native1 style", raster(a, 0.70, frame=frame)),
                ("Tegaki learner1 style", raster(b, 0.70, frame=frame)),
            ],
            out / "styles.png",
        )
        montage(
            [
                (
                    "Tegaki native1 / directed starts in red",
                    raster(a, 0.70, centerlines=True, frame=frame),
                ),
                (
                    "Tegaki learner1 / directed starts in red",
                    raster(b, 0.70, centerlines=True, frame=frame),
                ),
            ],
            out / "centerlines.png",
        )
        kana = SCENARIOS["kana"][0]
        older = engine.document(kana, method="dictionary", compact=True)
        newer = engine.document(kana, method="dictionary")
        frame = union([older, newer])
        for key, label, doc in (
            ("kana-compact", "Initial tighter layout", older),
            ("kana-spaced", "Protected ink clearance", newer),
        ):
            save(out, key, doc, frame)
            tasks.append((key, kana, False))
        montage(
            [
                ("Initial tighter layout", raster(older, 0.70, frame=frame)),
                ("Protected ink clearance", raster(newer, 0.70, frame=frame)),
            ],
            out / "spacing-iteration.png",
        )
        text = REFERENCE_TEXT
        base = writer.make(text)
        draft = flat_width(compose(base, rhythm, "excess"))
        a = engine.document(text)
        captured = from_capture(a, records, "native")
        mixed = engine.document(text, method="mixed")
        controls = [
            ("Measured separate test glyphs", captured),
            ("Current generator", flat_width(base)),
            ("Excess geometry", draft),
            ("Mixed unrelated writers", mixed),
            ("One selected writer", a),
        ]
        if model is not None:
            direct_example(out, engine)
            controls.append(
                (
                    "Coordinate GRU / generated pen states",
                    engine.document(text, method="direct"),
                )
            )
        frame = union([doc for _, doc in controls])
        rows = [(label, raster(doc, 0.70, frame=frame)) for label, doc in controls]
        rows.insert(1, ("Klee One outline control", outlines(text, writer)))
        montage(rows, out / "controls.png")
        for index, (_, image) in enumerate(rows):
            key = f"control-{index + 1:02d}"
            png(image, out / f"{key}.png")
            tasks.append((key, text, False))
        for label, doc in controls:
            report.append(measure("captured-control", doc) | {"variant": label})
        export_csv(out / "held-strokes.csv", held_scores(engine, records))
        real_page(root, out, engine, writer)
    export_csv(out / "documents.csv", report)
    if include_ocr or ndl:
        scores = recognition(tasks, out, assets, ndl=False)
        if ndl:
            second = [
                (label, text, vertical)
                for label, text, vertical in tasks
                if label.rsplit("-", 1)[-1] in {"rhythm", "dictionary", "hybrid"}
                and label.startswith(("observed-line", "kana", "mixed"))
            ]
            scores += [
                r
                for r in recognition(second, out, assets, ndl=True)
                if r["recognizer"] == "NDLOCR-Lite"
            ]
        export_csv(out / "recognition.csv", scores)


def guarded_trial(root, ocr=False, ndl=False):
    out = root / "runs/observed-hand"
    source = out / "sources"
    acquire(source)
    records = load(source, root / "docs/observed-hand-results/strokelod-xy.json")
    assets = root / "runs/natural-hand/assets"
    acquire_fonts(assets, ocr or ndl)
    original = read_json(root / "docs/natural-hand-results/model.json")
    metrics, tasks = [], []
    with Reference(root / "data/kanjivg.zip") as refs:
        writer = Writer(refs, assets, original)
        engine = Engine(records, refs, fallback=writer)
        for name in ("observed-line", "letter", "kana", "complex", "vertical", "mixed"):
            text, direction = SCENARIOS[name]
            docs = [
                engine.document(text, method=m, direction=direction)
                for m in ("hybrid", "guarded")
            ]
            frame = union(docs)
            previews = []
            for doc in docs:
                method = doc["method"]
                key = f"trial-{name}-{method}"
                previews.append((method, save(out, key, doc, frame)))
                metrics.append(measure(name, doc))
                tasks.append((key, text, direction == "vertical"))
            montage(
                previews,
                out / f"guarded-{name}.png",
                side_by_side=direction == "vertical",
            )
    export_csv(out / "guarded-documents.csv", metrics)
    if ocr or ndl:
        scores = recognition(tasks, out, assets, ndl=False)
        if ndl:
            selected = [
                t
                for t in tasks
                if any(f"-{k}-" in t[0] for k in ("observed-line", "kana", "mixed"))
            ]
            scores.extend(
                r
                for r in recognition(selected, out, assets, ndl=True)
                if r["recognizer"] == "NDLOCR-Lite"
            )
        export_csv(out / "guarded-recognition.csv", scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ocr", action="store_true")
    p.add_argument("--ndl", action="store_true")
    p.add_argument("--epochs", type=int, default=110, help="Set 0 to omit local GRU")
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--guarded-trial", action="store_true")
    a = p.parse_args()
    if a.epochs < 0:
        p.error("--epochs must be nonnegative")
    if a.guarded_trial:
        guarded_trial(Path.cwd(), ocr=a.ocr, ndl=a.ndl)
    else:
        build(
            Path.cwd(), include_ocr=a.ocr, ndl=a.ndl, epochs=a.epochs, retrain=a.retrain
        )


if __name__ == "__main__":
    main()
