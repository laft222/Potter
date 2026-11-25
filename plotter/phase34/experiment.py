"""Re-fit the existing writer profile and evaluate generated unseen glyphs and lines."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

from ..data import atomic_bytes, digest, read_json, write_json
from ..phase2.data import read_pack
from ..phase24.model import StyleEngine, family
from ..phase30.corpus import Catalog, Study
from ..phase30.metrics import describe, errors
from ..phase30.metrics import sample as describe_paths
from ..phase30.paragraph import runs
from ..phase31.metrics import apply, sample
from ..stroke_evaluate import export_csv
from .lines import line_errors, place, writer_gaps
from .source import fetch_support, validate_split
from .teacher import build, calibrate, encode, load_page, visible_affine
from .visuals import manuscript_crop, sheet

METHODS = (
    "archived",
    "reencoded",
    "native_B",
    "native_D",
    "D_selected_control",
    "D_selected_native",
)
NOVEL_TEXT = "電荷分布を再計算する。"
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)


def build_page(job):
    page_path, rows, reference, output = job
    page = load_page(page_path)
    from ..data import Reference

    with Reference(reference) as bank:
        for row in rows:
            glyph = bank.read(row["character"])
            trials = {m: build(row, glyph, page, m) for m in "BD"}
            write_json(
                output / "teachers" / f"{row['source_page']}-{row['index']}.json",
                trials,
            )
    print(f"Prepared {rows[0]['source_page']} ({len(rows)})", flush=True)


def profile_rows(rows, records, glyphs):
    methods = defaultdict(list)
    for row in rows:
        evidence = records[row["sample"]]
        base = encode(
            row, glyphs[row["character"]], [np.asarray(p) for p in row["image_curves"]]
        )
        methods["archived"].append(row)
        methods["reencoded"].append(base)
        for m in "BD":
            candidate = evidence[m]
            curves = [np.asarray(p) for p in candidate["curves"]]
            adapted = (
                encode(row, glyphs[row["character"]], curves)
                if candidate["accepted"]
                else base
            )
            methods["native_" + m].append(adapted)
            if m == "D" and candidate["accepted"]:
                methods["D_selected_control"].append(base)
                methods["D_selected_native"].append(adapted)
    return methods


def metrics(paths, row):
    target = describe([np.asarray(row["page_ink_skeleton"])], skeleton=True)
    shape = describe(describe_paths(paths))
    return errors(shape, target)


def aggregate(rows, groups):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in groups)].append(row)
    return [
        {
            **dict(zip(groups, key, strict=True)),
            "n": len(items),
            **{
                k: mean([row[k] for row in items if row.get(k) is not None])
                for k in ("chamfer", "aspect_error", "whitespace_error")
            },
        }
        for key, items in sorted(buckets.items())
    ]


def get_model(rows, catalog, records, seed):
    engine = StyleEngine(catalog)
    profiles = {}
    offsets = {}
    for writer in sorted({r["writer"] for r in rows}):
        own = [r for r in rows if r["writer"] == writer]
        offsets[writer] = visible_affine(own, catalog.glyphs)
        for label, examples in profile_rows(own, records, catalog.glyphs).items():
            if len({r["character"] for r in examples}) >= 3:
                profiles.setdefault(writer, {})[label] = engine.train(
                    examples, [], {"writer_id": writer}, seed, include_native=False
                )
    return engine, profiles, offsets


def run(root, workers=3, budget=24, prepare_only=False):
    previous = root / "runs/phase2.9"
    source = Study(root / "phase30.toml")
    cache_root = root / "runs/teacher-retraining"
    out = cache_root if budget == 24 else cache_root / f"budget-{budget}"
    support = read_pack(previous / "support.json.gz")
    queries = read_pack(source.out / "query.json.gz")
    declared = read_json(previous / "split.json")["samples"]
    permitted = {
        r["sample"]
        for key in ("validation_support", "test_support")
        for r in declared[key]
    }
    if permitted != {r["sample"] for r in support}:
        raise ValueError("The supplied support set differs from the locked split")
    validate_split(support, queries["validation"] + queries["test"])
    assets = fetch_support(
        support, previous / "extra/sources/manifest.json", cache_root
    )
    signature = {
        "source": digest(previous / "support.json.gz"),
        "teacher": digest(Path(__file__).with_name("teacher.py")),
    }
    stamp = cache_root / "teacher-cache.json"
    if not stamp.is_file() or read_json(stamp) != signature:
        batch = [
            (
                path,
                [r for r in support if r["source_page"] == page],
                root / source.spec["reference"],
                cache_root,
            )
            for page, path in assets.items()
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(build_page, batch))
        write_json(stamp, signature)
    if prepare_only:
        return
    records = {
        r["sample"]: read_json(
            cache_root / "teachers" / f"{r['source_page']}-{r['index']}.json"
        )
        for r in support
    }
    # Fix the budget independently of teacher quality, geometry, and held images.
    limited = []
    for writer in sorted({r["writer"] for r in support}):
        own = [r for r in support if r["writer"] == writer]
        ordered = sorted(own, key=lambda r: r["sample"])
        from random import Random

        Random(source.spec["seed"]).shuffle(ordered)
        limited.extend(ordered[:budget])
    repertoire = sorted(
        {r["character"] for r in limited + queries["validation"] + queries["test"]}
    )
    from ..data import Reference

    with Reference(root / source.spec["reference"]) as ref:
        novel_text = (
            NOVEL_TEXT if all(ref.has(c) for c in NOVEL_TEXT) else "電荷分布再計算開始"
        )
    repertoire = sorted(set(repertoire) | set(novel_text))
    catalog = Catalog(root / source.spec["reference"], repertoire)
    engine, profiles, offsets = get_model(
        limited, catalog, records, source.spec["seed"]
    )
    write_json(
        out / "fit.json",
        {
            "profiles": profiles,
            "aspect_offsets": offsets,
            "samples": [r["sample"] for r in limited],
        },
    )
    cache = {}

    def generated(writer, char, method):
        key = (writer, char, method)
        if key not in cache:
            ref = catalog.canonical(char)[0]
            cache[key] = (
                ref
                if method == "canonical"
                else engine.transform(
                    profiles[writer][method], char, ref, "mean", 1.0, guard=0.75
                )[0]
            )
        return cache[key]

    rows = []

    def score(fold, method, fn):
        for row in queries[fold]:
            writer = row["writer"]
            if writer not in profiles or (
                method in METHODS and method not in profiles[writer]
            ):
                continue
            paths = fn(writer, row["character"])
            rows.append(
                {
                    "fold": fold,
                    "method": method,
                    **{k: row[k] for k in ("writer", "character", "sample")},
                    **metrics(paths, row),
                }
            )

    for method in ("canonical", *METHODS):
        score("validation", method, lambda w, c, m=method: generated(w, c, m))
    print("Validation generation complete", flush=True)
    eligible = {"archived", "reencoded", "native_B", "native_D"}
    fit_scores = [
        r
        for r in aggregate(rows, ("fold", "method"))
        if r["fold"] == "validation" and r["method"] in eligible
    ]
    base = min(fit_scores, key=lambda r: r["chamfer"])["method"]

    def calibrated(writer, char, amount):
        offset = offsets[writer].get(family(char), offsets[writer]["all"])
        return calibrate(
            generated(writer, char, base), offset, amount, catalog.canonical(char)[0]
        )

    for amount in STRENGTHS:
        score(
            "validation",
            f"calibration_{amount}",
            lambda w, c, a=amount: calibrated(w, c, a),
        )
    calibration_scores = [
        r
        for r in aggregate(rows, ("fold", "method"))
        if r["method"].startswith("calibration_")
    ]
    selected = min(calibration_scores, key=lambda r: (r["chamfer"], r["aspect_error"]))
    amount = float(selected["method"].split("_")[-1])
    for method in ("canonical", *METHODS):
        score("test", method, lambda w, c, m=method: generated(w, c, m))
    score("test", "selected", lambda w, c: calibrated(w, c, amount))
    print("Test generation complete", flush=True)
    contrasts = []
    test_writers = sorted({r["writer"] for r in queries["test"]} & profiles.keys())
    for row in queries["test"]:
        writer, char = row["writer"], row["character"]
        if writer not in test_writers or len(test_writers) != 2:
            continue
        other = next(w for w in test_writers if w != writer)
        for mode, factory in (
            ("archived", lambda w, c=char: generated(w, c, "archived")),
            ("selected", lambda w, c=char: calibrated(w, c, amount)),
        ):
            own = metrics(factory(writer), row)["chamfer"]
            donor = metrics(factory(other), row)["chamfer"]
            contrasts.append(
                {
                    "writer": writer,
                    "donor": other,
                    "sample": row["sample"],
                    "character": char,
                    "method": mode,
                    "own_chamfer": own,
                    "donor_chamfer": donor,
                    "own_preferred": own < donor,
                }
            )
    export_csv(out / "writer-contrast.csv", contrasts)
    export_csv(out / "glyphs.csv", rows)
    export_csv(out / "summary.csv", aggregate(rows, ("fold", "method")))
    export_csv(out / "writers.csv", aggregate(rows, ("fold", "writer", "method")))
    teachers = []
    ids = {r["sample"] for r in limited}
    for sid, entry in records.items():
        for method, data in entry.items():
            b, a = data["before"], data["after"]
            teachers.append(
                {
                    "sample": sid,
                    "writer": data["writer"],
                    "character": data["character"],
                    "method": method,
                    "fit_budget": sid in ids,
                    "accepted": data["accepted"],
                    "replaced": len(data["substituted"]),
                    "before_iou": b["ink_iou"],
                    "after_iou": a["ink_iou"],
                    "before_outside": b["outside_raw"],
                    "after_outside": a["outside_raw"],
                }
            )
    export_csv(out / "teachers.csv", teachers)
    write_json(
        out / "summary.json",
        {
            "base": base,
            "strength": amount,
            "budget": budget,
            "train": len(limited),
            "held": {
                f: sorted({r["sample"] for r in rows if r["fold"] == f})
                for f in queries
            },
            "missing_profiles": sorted(
                {r["writer"] for rr in queries.values() for r in rr} - profiles.keys()
            ),
            "input_hashes": {
                name: digest(path)
                for name, path in {
                    "support": previous / "support.json.gz",
                    "query": source.out / "query.json.gz",
                    "kanjivg": root / source.spec["reference"],
                }.items()
            },
        },
    )
    render(
        out,
        source,
        queries,
        limited,
        assets,
        records,
        rows,
        generated,
        calibrated,
        amount,
        novel_text,
    )
    layout = read_json(out / "layout-selection.json")
    usable = {
        "reference_sha256": catalog.model_hash,
        "base": base,
        "strength": amount,
        "layout": layout["layout"],
        "writer_gaps": layout["writer_gaps"],
        "aspect_offsets": offsets,
        "profiles": {
            w: {m: p for m, p in group.items() if m in {base, "archived", "native_D"}}
            for w, group in profiles.items()
        },
    }
    atomic_bytes(
        out / "generation-profile.json",
        (
            json.dumps(
                usable, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
            + "\n"
        ).encode(),
    )
    print("Completed", base, amount, flush=True)


def render(
    out,
    source,
    queries,
    limited,
    assets,
    records,
    scores,
    generated,
    calibrated,
    amount,
    novel_text,
):
    test = queries["test"]
    index = {r["sample"]: r for r in test}
    pairs = defaultdict(dict)
    for row in scores:
        if row["fold"] == "test":
            pairs[row["sample"]][row["method"]] = row
    selected = [
        sid
        for sid, rr in pairs.items()
        if {"archived", "selected", "native_D"} <= rr.keys()
    ]

    def gain(sid):
        return pairs[sid]["archived"]["chamfer"] - pairs[sid]["selected"]["chamfer"]

    def native_gain(sid):
        return pairs[sid]["reencoded"]["chamfer"] - pairs[sid]["native_D"]["chamfer"]

    best, worst = max(selected, key=gain), min(selected, key=gain)
    alternatives = [max(selected, key=native_gain), min(selected, key=native_gain)]
    sample_ids = list(dict.fromkeys([best, worst, *alternatives]))
    figures = []
    for sid in sample_ids:
        row = index[sid]
        writer, char = row["writer"], row["character"]
        path = source.out / "sources" / f"{row['source_page']}.jpg"
        original = manuscript_crop(path, [row["original_polygon"]])
        panels = [(original, [], sid)]
        for method in ("archived", "native_D", "selected"):
            paths = (
                calibrated(writer, char, amount)
                if method == "selected"
                else generated(writer, char, method)
            )
            panels.append(
                (None, sample(paths), f"Chamfer {pairs[sid][method]['chamfer']:.2f}")
            )
        figures.append(panels)
    sheet(
        out / "glyphs.png",
        "Held glyphs: best and worst differences",
        [
            "Manuscript",
            "Archived teacher fit",
            "Native-D teacher fit",
            "Validation-selected",
        ],
        figures,
    )
    approved = [r for r in limited if records[r["sample"]]["D"]["accepted"]]
    if approved:
        row = max(
            approved,
            key=lambda r: (
                records[r["sample"]]["D"]["after"]["ink_iou"]
                - records[r["sample"]]["D"]["before"]["ink_iou"]
            ),
        )
        example = records[row["sample"]]["D"]
        page = load_page(assets[row["source_page"]])
        img = page.working.crop(row["box"])
        to_crop = np.asarray(example["from_cell"])
        original = manuscript_crop(
            assets[row["source_page"]], [row["original_polygon"]]
        )
        tiles = [(original, [], row["sample"])]
        for key in ("archive", "curves"):
            p = sample([apply(np.asarray(p), to_crop) for p in example[key]])
            stats = example["before" if key == "archive" else "after"]
            tiles.append((img, p, f"ink IoU {stats['ink_iou']:.3f}"))
        sheet(
            out / "teachers.png",
            "Training support: same crop and label",
            ["Manuscript", "Archived teacher", "Selected native paths"],
            [tiles],
        )
        write_json(
            out / "teacher-example.json",
            {
                "sample": row["sample"],
                "character": row["character"],
                "metrics": [example["before"], example["after"]],
            },
        )
    page_manifest = read_json(source.previous / "extra/sources/manifest.json")["pages"]
    directions = {p: r["polygons"][0]["direction"] for p, r in page_manifest.items()}
    gaps = writer_gaps(limited, directions)
    allowed_writers = {r["writer"] for r in limited}
    by_fold = {}
    for fold, records_ in queries.items():
        groups = defaultdict(list)
        for row in records_:
            if row["writer"] in allowed_writers:
                groups[row["writer"], row["source_page"]].append(row)
        by_fold[fold] = sorted(
            [line for group in groups.values() for line in runs(group)],
            key=lambda r: (-len(r), r[0]["sample"]),
        )

    def position(line, method, layout):
        writer, direction = line[0]["writer"], line[0]["direction"]
        chars = [r["character"] for r in line]
        glyphs = [
            calibrated(writer, c, amount)
            if method == "selected"
            else generated(writer, c, method)
            for c in chars
        ]
        return place(
            glyphs,
            chars,
            direction,
            layout,
            gaps.get((writer, direction), 0.11) if layout == "writer_gap" else 0.11,
        )

    def layout_rows(fold, method, layout):
        result = []
        for line in by_fold[fold]:
            info = line_errors(position(line, method, layout), line)
            result.append(
                {
                    "fold": fold,
                    "writer": line[0]["writer"],
                    "page": line[0]["source_page"],
                    "direction": line[0]["direction"],
                    "text": "".join(r["character"] for r in line),
                    "first": line[0]["sample"],
                    "method": method,
                    "layout": layout,
                    "characters": len(line),
                    **info,
                }
            )
        return result

    variants = ("grid", "constant_gap", "writer_gap")
    validation = {
        layout: layout_rows("validation", "selected", layout) for layout in variants
    }
    layout = min(
        variants,
        key=lambda a: mean(r["gap_mae"] + r["step_mae"] for r in validation[a]),
    )
    layout_scores = [r for group in validation.values() for r in group]
    layout_scores += [
        r
        for method in ("archived", "native_D", "selected")
        for option in variants
        for r in layout_rows("test", method, option)
    ]
    export_csv(out / "layout.csv", layout_scores)
    write_json(
        out / "layout-selection.json",
        {
            "layout": layout,
            "criteria": "gap_mae_plus_step_mae",
            "writer_gaps": [[a, b, g] for (a, b), g in sorted(gaps.items())],
        },
    )
    excerpts = by_fold["test"]
    examples = []
    line_rows = []
    line_metrics = []
    for line in excerpts:
        writer, page, direction = (
            line[0][k] for k in ("writer", "source_page", "direction")
        )
        for method in ("archived", "native_D", "selected"):
            vals = [pairs[r["sample"]][method] for r in line]
            line_metrics.append(
                {
                    "writer": writer,
                    "page": page,
                    "direction": direction,
                    "text": "".join(r["character"] for r in line),
                    "first": line[0]["sample"],
                    "method": method,
                    "characters": len(line),
                    "chamfer": mean(r["chamfer"] for r in vals),
                }
            )
    seen = set()
    for line in excerpts:
        writer, page, direction = (
            line[0]["writer"],
            line[0]["source_page"],
            line[0]["direction"],
        )
        if writer in seen:
            continue
        seen.add(writer)
        original = manuscript_crop(
            source.out / "sources" / f"{page}.jpg",
            [r["original_polygon"] for r in line],
        )
        text = "".join(r["character"] for r in line)
        example = {
            "text": text,
            "writer": writer,
            "source_page": page,
            "direction": direction,
            "methods": {},
        }
        tiles = [(original, [], f"page {page} / {len(text)} unseen")]
        for method in ("archived", "native_D", "selected"):
            arranged = position(
                line, method, layout if method == "selected" else "grid"
            )
            example["methods"][method] = [
                [np.asarray(p).round(5).tolist() for p in glyph] for glyph in arranged
            ]
            tiles.append(
                (None, [p for glyph in arranged for p in sample(glyph)], method)
            )
        examples.append(example)
        line_rows.append(tiles)
    if line_rows:
        sheet(
            out / "sentences.png",
            "Held manuscript excerpts and generated Bézier paths",
            [
                "Manuscript",
                "Archived teacher fit",
                "Native-D teacher fit",
                "Validation-selected",
            ],
            line_rows,
            (280, 203),
            shared=True,
        )
    novel = []
    novel_rows = []
    for writer in sorted({r["writer"] for r in limited if r["writer"] != "jawild_7"}):
        arranged = {}
        tiles = []
        for method in ("archived", "native_D", "selected"):
            glyphs = [
                calibrated(writer, c, amount)
                if method == "selected"
                else generated(writer, c, method)
                for c in novel_text
            ]
            positioned = place(
                glyphs,
                novel_text,
                "horizontal",
                layout if method == "selected" else "grid",
                gaps.get((writer, "horizontal"), 0.11)
                if layout == "writer_gap"
                else 0.11,
            )
            arranged[method] = [
                [np.asarray(p).round(5).tolist() for p in glyph] for glyph in positioned
            ]
            tiles.append(
                (None, [p for glyph in positioned for p in sample(glyph)], writer)
            )
        known = {r["character"] for r in limited if r["writer"] == writer}
        novel.append(
            {
                "text": novel_text,
                "writer": writer,
                "unseen": [c for c in dict.fromkeys(novel_text) if c not in known],
                "methods": arranged,
            }
        )
        novel_rows.append(tiles)
    sheet(
        out / "novel-sentence.png",
        "Novel text: independent writer profiles",
        ["Archived teacher fit", "Native-D teacher fit", "Validation-selected"],
        novel_rows,
        (390, 134),
        shared=True,
    )
    export_csv(out / "lines.csv", line_metrics)
    write_json(
        out / "sentences.json",
        {
            "stroke_order": "KanjiVG prior; within-character order is inferred",
            "curves": "cubic Bezier; page-grid units",
            "examples": examples,
            "gallery_glyphs": sample_ids,
            "novel": novel,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    run(Path.cwd(), args.workers, args.budget, args.prepare_only)


if __name__ == "__main__":
    main()
