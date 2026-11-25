"""Evaluate locked character partitions, component transfer, and held-out writer adaptation."""

import logging
from collections import defaultdict

import numpy as np

from ..data import Reference, digest, read_json, write_json
from ..geometry import arc_samples
from ..phase12.curves import warp_glyph
from ..stroke_evaluate import export_csv
from ..stroke_metrics import compare_curves, mean_metrics
from .data import read_pack, write_pack
from .model import (
    METHODS,
    adapt,
    build_curves,
    diverse,
    predict,
    train,
    variation_modes,
)
from .structure import FeatureStore, bounds

LOG = logging.getLogger(__name__)


def cohort(desc, coverage):
    identities = {p[0] for p in desc["parts"]}
    return (
        "parts_seen"
        if identities <= coverage
        else ("parts_mixed" if identities & coverage else "parts_unseen")
    )


def active(data, cutoff):
    return [(c, r) for c, r in data["rows"].items() if r["confidence"] >= cutoff]


def measures(pred, target, part):
    stats, _, _ = compare_curves(pred, target, samples=25)
    lines = ([arc_samples(c, 14) for c in curves] for curves in (pred, target))
    lines = tuple(lines)
    names = (
        "stroke_chamfer",
        "frechet",
        "start_error",
        "end_error",
        "curvature_mae",
        "heading_error_deg",
        "length_error",
        "relative_position_error",
        "new_crossings",
        "missing_crossings",
        "new_connections",
        "missing_connections",
        "seam_gap_max",
    )
    values = {name: stats[name] for name in names}
    # Independent component placement and whole-character balance in the KanjiVG cell.
    centers = []
    ratios = []
    for _, _, i in part:
        a, b = (bounds(np.concatenate([x[k] for k in i])) for x in lines)
        centers.append(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)))
        ratios.append(np.abs((a[1] - a[0]) - (b[1] - b[0])).mean())
    a, b = (bounds(np.concatenate(x)) for x in lines)
    values["component_center_error"] = float(np.mean(centers))
    values["component_size_error"] = float(np.mean(ratios))
    values["glyph_center_error"] = float(
        np.linalg.norm(a.mean(axis=0) - b.mean(axis=0))
    )
    values["glyph_extent_error"] = float(np.abs((a[1] - a[0]) - (b[1] - b[0])).mean())
    return values


def evaluate(
    rows, model, store, subset, budget, methods=METHODS, adapter=None, style="faithful"
):
    coverage = set(model.get("coverage", []))
    trained = set(model["train_characters"]) | set(
        adapter["train_characters"] if adapter else ()
    )
    result = []
    for c, target in rows:
        glyph = store.glyphs[c]
        block = store(c)
        case = "seen" if c in trained else cohort(block, coverage)
        truth = warp_glyph(
            glyph, np.asarray(target["global"]), np.asarray(target["local"])
        )
        for method in methods:
            factor = 1.0
            if method == "reference":
                curves = [s.cubics for s in glyph.strokes]
            else:
                g, local = predict(model, block, method, adapter)
                curves, factor = build_curves(glyph, g, local, style)
            vals = measures(curves, truth, block["parts"])
            result.append(
                {
                    "subset": subset,
                    "character": c,
                    "strokes": len(glyph.strokes),
                    "case": case,
                    "source_kind": target["kind"],
                    "budget": budget,
                    "method": method,
                    "style": style,
                    "confidence": target["confidence"],
                    "applied_factor": factor,
                    **vals,
                }
            )
    return result


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        tag = (r["subset"], r["budget"], r["method"], r["style"])
        groups[*tag, "all"].append(r)
        groups[*tag, r["case"]].append(r)
    return [
        {
            "subset": a,
            "budget": b,
            "method": c,
            "style": d,
            "case": e,
            "count": len(rs),
            **mean_metrics(
                [
                    {
                        k: v
                        for k, v in r.items()
                        if k
                        not in {
                            "subset",
                            "budget",
                            "method",
                            "style",
                            "case",
                            "character",
                            "source_kind",
                            "strokes",
                        }
                    }
                    for r in rs
                ]
            ),
        }
        for (a, b, c, d, e), rs in groups.items()
    ]


def benchmark(plan):
    root = plan.output
    split = read_json(root / "split.json")
    prev = plan.phase14.source.previous
    with Reference(prev.base.reference) as ref:
        source = ref.source
        if split["source"] != source:
            raise ValueError("KanjiVG differs from the experimental partition")
        glyphs = {c: ref.read(c) for c in plan.repertoire if ref.has(c)}
        from ..phase12.data import kana_glyphs

        glyphs.update(kana_glyphs(ref))
    store = FeatureStore(glyphs)

    def load(writer, part):
        data = read_pack(root / "teachers" / writer / f"{part}.json.gz")
        expected = set(split[part])
        if (
            data["reference"] != source
            or data["split"] != part
            or set(data["rows"]) - expected
        ):
            raise ValueError(
                "Unexpected target file or target glyph outside its declared partition"
            )
        return data

    primary = load(plan.primary, "train")
    teaching = diverse(active(primary, plan.confidence), store, plan.seed)
    dev = active(load(plan.primary, "validation"), plan.confidence)
    models = {}
    val_rows = []
    for budget in plan.budgets:
        n = len(teaching) if budget == "all" else int(budget)
        examples = teaching[:n]
        if len(examples) != n:
            raise ValueError(
                f"Only {len(teaching)} usable training samples for budget {budget}"
            )
        model = train(examples, store, plan.seed)
        val_rows.extend(
            evaluate(dev, model, store, "validation", budget, ("reference", *METHODS))
        )
        models[budget] = model
        LOG.info("Trained and evaluated %s shapes for %s", len(examples), budget)
    full = models["all"]
    dev_means = summarize(val_rows)
    selection = [
        r
        for r in dev_means
        if r["method"] in METHODS and r["case"] == "all" and r["budget"] == "all"
    ]
    selected = min(selection, key=lambda r: r["stroke_chamfer"])["method"]
    full["default"] = selected
    full["variation"] = variation_modes(full, teaching, store, selected)
    full["source"] = source
    full["writer"] = primary["source"]
    full["coverage"] = sorted(full["coverage"])
    full["kind"] = "kanji-stroke-model"
    out = root / "models"
    write_pack(out / f"{plan.primary}.json.gz", full)
    write_pack(
        out / "training-fit.json.gz",
        {
            "source": source,
            "writer": primary["source"],
            "split": "train",
            "rows": dict(teaching),
        },
    )
    for budget, m in models.items():
        if budget != "all":
            write_pack(
                out / f"{plan.primary}-{budget}.json.gz",
                {
                    **m,
                    "default": selected,
                    "variation": variation_modes(
                        m, teaching[: int(budget)], store, selected
                    ),
                    "source": source,
                    "writer": full["writer"],
                    "kind": "kanji-stroke-model",
                },
            )
    # Only at this point are the independent primary test targets opened.
    test = active(load(plan.primary, "test"), plan.confidence)
    result = val_rows[:]
    for budget, m in models.items():
        result.extend(evaluate(test, m, store, "test", budget, ("reference", *METHODS)))
        result.extend(
            evaluate(
                teaching[: min(55, len(m["train_characters"]))],
                m,
                store,
                "train_sample",
                budget,
                ("reference", selected),
            )
        )
    result.extend(
        evaluate(test, full, store, "test", "all", (selected,), style="letter")
    )
    kana_source = (
        read_json(prev.output / "teachers" / plan.primary / "train.json")
        if (prev.output / "teachers" / plan.primary / "train.json").exists()
        else None
    )
    if kana_source:
        kana_teachers = kana_source["records"]
    else:
        kana_teachers = read_json(
            plan.phase14.source.output / "teachers" / f"{plan.primary}.json"
        )["records"]
    allowed = set(read_json(prev.output / "population.json")["training_characters"])
    kana = [
        (r["character"], r)
        for r in kana_teachers
        if r["character"] in allowed and r["confidence"] >= plan.confidence
    ]
    only_kana = train(
        kana,
        store,
        plan.seed,
        ("glyph", "stroke_stats", "stroke_rbf", "component", "hierarchical"),
    )
    result.extend(
        evaluate(
            test,
            only_kana,
            store,
            "kana_only",
            len(kana),
            (
                "reference",
                "glyph",
                "stroke_stats",
                "stroke_rbf",
                "component",
                "hierarchical",
            ),
        )
    )
    other = [load(w, "train") for w in plan.writers]
    shared_items = [r for bundle in other for r in active(bundle, plan.confidence)]
    transfer_method = "hierarchical"
    common = train(shared_items, store, plan.seed, ("hierarchical",))
    common.update(
        {
            "default": transfer_method,
            "variation": variation_modes(common, shared_items, store, transfer_method),
            "source": source,
            "writer": {
                "name": "shared font population",
                "sources": [o["source"] for o in other],
            },
            "kind": "kanji-stroke-model",
        }
    )
    shared_path = out / "shared.json.gz"
    write_pack(shared_path, common)
    shared_hash = digest(shared_path)
    result.extend(evaluate(test, common, store, "held_writer", 0, (transfer_method,)))
    for n in (50, 100):
        profile = adapt(common, teaching[:n], store, transfer_method)
        write_json(
            out / f"adapt-{plan.primary}-{n}.json",
            {
                "method": transfer_method,
                "writer": full["writer"],
                "adapter": profile,
                "model_sha256": shared_hash,
            },
        )
        result.extend(
            evaluate(
                test,
                common,
                store,
                "held_writer",
                n,
                (transfer_method,),
                adapter=profile,
            )
        )
    summary = summarize(result)
    export_csv(root / "benchmark" / "characters.csv", result)
    export_csv(root / "benchmark" / "methods.csv", summary)
    write_json(
        root / "benchmark" / "report.json",
        {
            "selected": selected,
            "selection_metric": "validation stroke_chamfer",
            "metric_samples": 25,
            "reference": source,
            "held_writer": plan.primary,
            "training_writers": list(plan.writers),
            "target_kind": "font_estimated",
            "observed_repeat_data": False,
            "reader_study": False,
            "primary_training": len(teaching),
            "supported": len(split["characters"]) - len(split["missing_reference"]),
            "dev_count": len(dev),
            "test_count": len(test),
            "kana_only_count": len(kana),
            "summary": summary,
            "primary_provenance": primary["source"],
            "other_provenance": [v["source"] for v in other],
        },
    )
    LOG.info("Validation selected %s. %d independent test glyphs.", selected, len(test))
