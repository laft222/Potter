"""Compare all backends against a frozen set of estimated Japanese centerlines."""

import json
import resource
from pathlib import Path
from time import perf_counter

from ..data import atomic_bytes, digest, read_json, write_json
from ..phase2.data import read_pack
from ..stroke_evaluate import export_csv
from ..stroke_metrics import mean_metrics
from .data import BUDGETS, DEMOS, LETTER, QUERY, WRITERS, StudyData, script
from .geometry import approximate, blend, decode, score
from .native import METHODS, native_prediction

ALL_METHODS = ("reference", *METHODS, "sdt", "hybrid")
NAMES = {
    "reference": "KanjiVG",
    "stroke_rbf": "筆画RBF",
    "hierarchical": "階層RBF",
    "gnn": "階層GNN",
    "sdt": "SDT",
    "hybrid": "SDT＋階層RBF",
    "target": "推定参考軌跡",
}


def evaluate(settings, output, seed):
    output = Path(output)
    data = StudyData(settings, seed, include_targets=True)
    raw = read_json(output / "sdt-raw.json")
    if raw["provenance"]["seed"] != seed or raw["provenance"]["teacher_hashes"] != {
        w: v["paths"] for w, v in data.writers.items()
    }:
        raise ValueError("SDT and Plotter partitions or teacher hashes differ")
    training = read_json(output / "training.json")
    if training["split_seed"] != seed:
        raise ValueError("SDT and Plotter split seeds differ")
    rows, conversion, shelf = [], [], {}
    for writer in WRITERS:
        entry = data.writers[writer]
        for budget in BUDGETS:
            key = f"{writer}-{budget}"
            model_path = output / "models" / f"{key}.json.gz"
            checkpoint = read_pack(model_path)
            support = entry["support"][:budget]
            source = raw["runs"][key]
            if not (checkpoint["support"] == source["support"] == support):
                raise ValueError(f"Comparison support mismatch for {key}")
            assert not set(support) & set(QUERY + "".join(DEMOS))
            model_hash = digest(model_path)
            shelf[key] = {
                "writer": entry["provenance"]["name"],
                "cohort": "same_source" if writer == "klee" else "held_out_native_base",
                "budget": budget,
                "plotter_checkpoint_sha256": model_hash,
                "sdt_checkpoint_sha256": raw["provenance"]["checkpoint_sha256"],
                "support": support,
                "glyphs": {},
            }
            chars = list(QUERY) + entry["seen"] + (list(DEMOS) if budget == 50 else [])
            for c in chars:
                glyph = data.glyphs[c]
                reference = [s.cubics for s in glyph.strokes]
                started = perf_counter()
                predictions = {"reference": reference}
                latency = {"reference": perf_counter() - started}
                adapters = {}
                for method in METHODS:
                    started = perf_counter()
                    curves, params = native_prediction(data, checkpoint, c, method)
                    predictions[method] = curves
                    latency[method] = perf_counter() - started
                    adapters[method] = params
                packed = source["glyphs"][c]
                started = perf_counter()
                sdt, decoded = decode(packed["tokens"], reference)
                polyline_seconds = perf_counter() - started
                latency["sdt"] = packed["batch_seconds_per_glyph"] + polyline_seconds
                if sdt:
                    _, smoothing = approximate(decoded["mapped_polylines"], sdt)
                    conversion.append(
                        {
                            "writer": writer,
                            "budget": budget,
                            "character": c,
                            "linear_bezier_geometry_error": 0.0
                            if not decoded["dot_repairs"]
                            else None,
                            **decoded,
                            **smoothing,
                        }
                    )
                predictions["sdt"] = sdt
                started = perf_counter()
                predictions["hybrid"], decision = blend(
                    glyph, predictions["hierarchical"], adapters["hierarchical"], sdt
                )
                latency["hybrid"] = (
                    latency["sdt"] + latency["hierarchical"] + perf_counter() - started
                )
                status = (
                    "demo_only"
                    if c in DEMOS
                    else "seen"
                    if c in entry["seen"]
                    else "unseen"
                )
                truth_row = (
                    entry["train"].get(c)
                    if status == "seen"
                    else entry["target"].get(c)
                )
                target = data.curves(c, truth_row) if truth_row else []
                records = {
                    m: [a.round(6).tolist() for a in curves]
                    for m, curves in predictions.items()
                }
                records["target"] = [a.round(6).tolist() for a in target]
                shelf[key]["glyphs"][c] = {"status": status, "curves": records}
                if status == "demo_only":
                    continue
                for method in ALL_METHODS:
                    scores = score(predictions[method], target)
                    rows.append(
                        {
                            "writer": writer,
                            "writer_cohort": shelf[key]["cohort"],
                            "budget": budget,
                            "character": c,
                            "script": script(c),
                            "seen": status,
                            "method": method,
                            "reference_kind": "font_estimated",
                            "generation_seconds_per_glyph": latency[method],
                            "hybrid_gate": decision if method == "hybrid" else None,
                            "ended": decoded["eos"] if method == "sdt" else None,
                            **scores,
                        }
                    )
    metrics = tuple(
        k
        for k in rows[0]
        if k
        not in {
            "writer",
            "writer_cohort",
            "budget",
            "character",
            "script",
            "seen",
            "method",
            "reference_kind",
            "hybrid_gate",
            "ended",
        }
    )
    groups = {}
    for r in rows:
        for w in (r["writer"], "pooled"):
            for script_id in (r["script"], "all"):
                key = (w, r["budget"], r["seen"], script_id, r["method"])
                groups.setdefault(key, []).append(r)
    summary = []
    for (writer, budget, condition, script_id, method), cohort in groups.items():
        summary.append(
            {
                "writer": writer,
                "budget": budget,
                "split": condition,
                "script": script_id,
                "method": method,
                "n": len(cohort),
                **mean_metrics([{k: r.get(k) for k in metrics} for r in cohort]),
                "hybrid_accepted": sum(r["hybrid_gate"] == "accepted" for r in cohort)
                if method == "hybrid"
                else None,
            }
        )
    export_csv(output / "characters.csv", rows)
    export_csv(output / "methods.csv", summary)
    export_csv(
        output / "conversion.csv",
        [{k: v for k, v in r.items() if k != "mapped_polylines"} for r in conversion],
    )
    write_json(output / "conversion.json", conversion)
    report = {
        "condition": "Estimated font centerlines; SDT pretrained on TUAT HANDS with public Japanese checkpoint. Pretraining character overlap unknown.",
        "writer_cohort": "Klee One is a font proxy for known-source fitting. The two adapted fonts are held out from their respective Plotter base; SDT pretraining identity overlap is not verified.",
        "seed": seed,
        "budgets": BUDGETS,
        "query": QUERY,
        "numbers": summary,
        "raw_provenance": raw["provenance"],
        "raw_sha256": digest(output / "sdt-raw.json"),
        "native_training": training,
        "evaluation_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "sdt_model_load_seconds": raw["model_load_seconds"],
    }
    write_json(output / "report.json", report)
    comparison = {
        "methods": NAMES,
        "queries": QUERY,
        "letter": LETTER.replace("を", ""),
        "runs": shelf,
        "seed": seed,
        "reference": data.source,
        "punctuation": {
            "。": {
                "status": "shared_punctuation",
                "curves": {
                    "reference": [s.cubics.tolist() for s in data.glyphs["。"].strokes]
                },
            }
        },
        "summary": [r for r in summary if r["script"] == "all"],
    }
    atomic_bytes(
        output / "comparison.json",
        json.dumps(
            comparison, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode(),
    )
    return data, shelf, raw
