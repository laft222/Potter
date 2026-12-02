"""Evaluate actual fitted outputs, held-out references, and Studio documents."""

import argparse
import csv
import json
import tomllib
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.distance import cdist

from ..geometry import arc_samples
from ..observed_hand.corpus import resample
from ..phase40.ink import film
from ..phase80.study import font
from ..phase90.study import report_fig, sample
from ..studio.service import Service
from .data import normalized, tegaki_rows
from .engine import vector


def render(paths, extent=113):
    result = Image.new("RGB", (extent, extent), "#fffefa")
    draw = ImageDraw.Draw(result)
    for p in paths:
        xy = (np.asarray(p) * 0.70 + 0.50) * extent
        if len(xy) == 1:
            x, y = xy[0]
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill="#212825")
        else:
            draw.line(list(map(tuple, xy)), fill="#212825", width=3, joint="curve")
    return result


def grid(rows, title, file):
    height = 132
    label = 155
    w = 112
    image = Image.new(
        "RGB", (label + w * len(rows[0][1]), height * len(rows) + 36), "#eaece7"
    )
    draw = ImageDraw.Draw(image)
    draw.text((10, 8), title, font=font(18), fill="#274545")
    for j, (name, glyphs) in enumerate(rows):
        y = j * height + 35
        draw.text((10, y + 30), name, font=font(15), fill="#273e42")
        for i, (cap, data) in enumerate(glyphs):
            x = label + i * w
            draw.text((x + 4, y), cap, font=font(13), fill="#273e42")
            pic = render(data, 105)
            image.paste(pic, (x, y + 20))
    image.save(file, optimize=True)


def sample_points(paths):
    return [resample(p, 44) for p in paths]


def contacts(paths):
    return [cdist(a, b).min() <= 0.026 for a, b in combinations(paths, 2)]


def scores(reference, generated):
    p, q = map(sample_points, (reference, generated))
    l, r = map(np.concatenate, (p, q))
    d = cdist(l, r)
    same = len(p) == len(q)
    return {
        "chamfer": float((d.min(0).mean() + d.min(1).mean()) * 0.5),
        "matched_count": int(same),
        "ordered_endpoint": float(
            np.linalg.norm(
                np.asarray(p)[:, [0, -1]] - np.asarray(q)[:, [0, -1]], axis=-1
            ).mean()
        )
        if same
        else None,
        "contact_disagreement": float(np.mean(np.not_equal(contacts(p), contacts(q))))
        if same and len(p) > 1
        else None,
        "extent_error": float(np.abs(np.ptp(l, axis=0) - np.ptp(r, axis=0)).mean()),
        "centroid_error": float(np.linalg.norm(l.mean(0) - r.mean(0))),
        "roughness": float(
            np.mean([np.linalg.norm(np.diff(x, n=2, axis=0), axis=1).mean() for x in q])
        ),
        "extra_strokes": max(0, len(q) - len(p)),
        "missing_strokes": max(0, len(p) - len(q)),
    }


def csv_file(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def kanji_audit(corpus, engine, base, out):
    examples = "練錬防妨決泣"
    primary = {"japanese-native1": "Native1", "japanese-learner1": "Learner1"}
    images = []
    table = []
    for writer, label in primary.items():
        rows = []
        for char in examples:
            r = next(
                row
                for row in corpus
                if row.get("original_fold") == "test"
                and row["writer"] == writer
                and row["character"] == char
            )
            ref = normalized([np.asarray(p) for p in r["paths"]])
            fitted = [arc_samples(vector(p, True), 44) for p in ref]
            glyph = next(
                engine.shapers["phase90"].shape_line(
                    char, base, lambda *_: {}, 0, lambda: None
                )
            )
            baseline = [
                (arc_samples(np.asarray(p["cubics"]), 44) - 50) / 80
                for p in glyph["strokes"]
            ]
            rows.append((char, ref, fitted, baseline))
            for mode, paths in (("C", fitted), ("A", baseline)):
                table.append(
                    {
                        "writer": writer,
                        "character": char,
                        "id": r["id"],
                        "method": mode,
                        **scores(ref, paths),
                    }
                )
        images += [
            (label + " · " + mode, [(c, data[i]) for c, *data in rows])
            for i, mode in enumerate(("measured", "Bezier", "Phase 9.0"))
        ]
    grid(images, "Kanji · ordered radicals and stroke shape", out / "kanji-audit.png")
    csv_file(out / "kanji-audit.csv", table)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("phase100.toml"))
    cli.add_argument("--out", type=Path, default=Path("runs/phase10.0"))
    args = cli.parse_args()
    out = args.out
    root = args.config.resolve().parent
    cfg = tomllib.loads(args.config.read_text())
    train = json.loads((out / "training.json").read_text())
    fitted = json.loads((out / "predictions.json").read_text())
    rows = [json.loads(r) for r in (out / "dataset.jsonl").read_text().splitlines()]
    engine = Service(root / "phase50.toml")
    samples = [
        r for r in rows if r["split"] in {"writer-test", "within-test", "unseen"}
    ]
    base = engine.normalize(
        {"settings": {"glyph_engine": "phase90", "shape_mode": "fixed", "variation": 0}}
    )["settings"]
    payload = {}
    metrics = []
    for r in samples:
        char = r["character"]
        reference = normalized([np.asarray(p) for p in r["paths"]])
        current = next(
            iter(
                engine.shapers["phase90"].shape_line(
                    char, base, lambda *_: {}, 0, lambda: None
                )
            )
        )
        a = [
            (arc_samples(np.asarray(s["cubics"]), 44) - 50) / 80
            for s in current["strokes"]
        ]
        outputs = {
            "A": a,
            "B": reference,
            "C": [arc_samples(vector(p, True), 44) for p in reference],
        }
        for key, pred in fitted.items():
            if r["id"] in pred:
                outputs[key] = [np.asarray(p) for p in pred[r["id"]]]
        payload[r["id"]] = outputs
        for name, generated in outputs.items():
            if generated:
                metrics.append(
                    dict(
                        split=r["split"],
                        writer=r["writer"],
                        character=char,
                        id=r["id"],
                        method=name,
                        **scores(reference, generated),
                    )
                )
    csv_file(out / "metrics.csv", metrics)
    summary = []
    for split, label in sorted({(row["split"], row["method"]) for row in metrics}):
        subset = [r for r in metrics if r["split"] == split and r["method"] == label]
        summary.append(
            {
                "split": split,
                "method": label,
                "n": len(subset),
                **{
                    k: float(np.mean([r[k] for r in subset if r[k] is not None]))
                    if any(r[k] is not None for r in subset)
                    else None
                    for k in list(subset[0])[5:]
                },
            }
        )
    csv_file(out / "summary.csv", summary)
    for name, split in (
        ("known", "writer-test"),
        ("unseen", "unseen"),
        ("worst", "within-test"),
    ):
        cases = [r for r in samples if r["split"] == split]
        if name == "worst":
            values = {m["id"]: m["chamfer"] for m in metrics if m["method"] == "F"}
            cases = sorted(
                (r for r in cases if r["id"] in values),
                key=lambda r: values[r["id"]],
                reverse=True,
            )
        unique = list({r["character"]: r for r in reversed(cases)}.values())[::-1][:7]
        methods = {
            "B": "Measured",
            "A": "Phase 9.0",
            "C": "Bezier",
            "D8": "AE · 8",
            "D32": "AE · 32",
            "D32-Q8": "AE · 8-bit latent",
            "E": "Content",
            "F": "Writer-conditioned",
            "F-reg": "Regularized F",
            "G": "Transformer",
        }
        if name == "unseen":
            methods = {k: methods[k] for k in ("B", "A", "D32", "G")}
        grid(
            [
                (
                    label,
                    [(r["character"], payload[r["id"]].get(key, [])) for r in unique],
                )
                for key, label in methods.items()
            ],
            f"Phase 10.0 · {name}",
            out / f"{name}.png",
        )
    corpus = rows
    path = root / cfg["study"]["tegaki"]
    if path.is_file():
        corpus = rows + list(tegaki_rows(path))
        kanji_audit(corpus, engine, base, out)
    choices = "あいかなのはま"
    viewers = {}
    for writer in ("lod-1", "lod-2", "lod-3", "japanese-native1", "japanese-learner1"):
        subset = [r for r in corpus if r["writer"] == writer]
        viewers[writer] = [
            (
                char,
                next(
                    (
                        normalized([np.asarray(p) for p in r["paths"]])
                        for r in subset
                        if r["character"] == char
                    ),
                    [],
                ),
            )
            for char in choices
        ]
    grid(
        list(viewers.items()),
        "Measured writer samples · missing glyphs are blank",
        out / "writers.png",
    )
    first = [r for r in samples if r["split"] == "writer-test"][:6]
    transformations = []
    for name in ("Raw", "Deduplicate", "Arc stations", "Bezier"):
        figures = []
        for r in first:
            p = normalized([np.asarray(x) for x in r["paths"]])
            if name == "Deduplicate":
                from ..observed_hand.corpus import clean

                p = [clean(x) for x in p]
            elif name == "Arc stations":
                p = [resample(x, 24) for x in p]
            elif name == "Bezier":
                p = payload[r["id"]]["C"]
            figures.append((r["character"], p))
        transformations.append((name, figures))
    grid(transformations, "Ordered XY conversion", out / "conversion.png")
    coverage = []
    defaults = {
        "paper": "A4",
        "size": 9,
        "variation": 0,
        "shape_mode": "fixed",
        "layout_mode": "fixed",
        "width_mm": 0.34,
        "phase100_ink": "uniform",
    }
    for name, entry in cfg["documents"].items():
        options = defaults | {"direction": entry.get("direction", "horizontal")}
        panels = []
        for label, setting in (
            ("A · Phase 9.0", {"glyph_engine": "phase90"}),
            (
                "B/H · measured",
                {
                    "glyph_engine": "phase100",
                    "phase100_method": "direct",
                    "phase100_writer": entry.get("writer", "lod-1"),
                },
            ),
            ("F/H · neural", {"glyph_engine": "phase100", "phase100_method": "neural"}),
            (
                "B + motion/ink",
                {
                    "glyph_engine": "phase100",
                    "phase100_method": "direct",
                    "phase100_ink": "motion",
                    "phase100_writer": entry.get("writer", "lod-1"),
                },
            ),
        ):
            d, t, f = sample(engine, entry["text"], options | setting)
            if label.startswith("A"):
                f = film(t, "oil", "uniform", width_mm=0.34)
            panels.append((label, (d, t, f)))
            count = Counter(
                g["source"]
                if not g.get("source_study", {}).get("fallback")
                or label.startswith("A")
                else "fallback"
                for g in d["glyphs"]
            )
            coverage.append(
                {
                    "document": name,
                    "method": label,
                    "total": len(d["glyphs"]),
                    "fallback": count["fallback"],
                    "sources": json.dumps(count, ensure_ascii=False),
                }
            )
        report_fig(
            panels,
            out / f"{name}.png",
            columns=2 if name == "vertical" else 1,
            scale=1.25,
        )
    csv_file(out / "coverage.csv", coverage)
    engine.close()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4), dpi=145, layout="constrained")
    for key in train["models"]:
        curve = [r for r in train["curve"] if r["model"] == key]
        trace = ax.plot(
            [r["epoch"] for r in curve], [r["validation"] for r in curve], label=key
        )[0]
        ax.plot(
            [r["epoch"] for r in curve],
            [r["train"] for r in curve],
            color=trace.get_color(),
            alpha=0.38,
            ls="--",
        )
    ax.set(
        xlabel="Epoch",
        ylabel="Composite objective",
        title="Validation (solid) and training (dashed)",
        yscale="log",
    )
    ax.legend()
    fig.savefig(out / "learning.png")


if __name__ == "__main__":
    main()
