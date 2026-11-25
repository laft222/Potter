"""Measure local shape, component geometry and topology separately on frozen queries."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from ..data import read_json, write_json
from ..geometry import arc_samples
from ..phase2.data import read_pack
from ..phase25.common import bounds
from ..phase27.shape import anchored
from ..stroke_evaluate import export_csv
from ..stroke_metrics import chamfer, self_crossings
from .corpus import crop_review, read_sources
from .inference import Engine
from .model import complexity, paths_of
from .tree import component_key, connections, dimensions, shape_boxes

METHODS = tuple("abcdef")


def unify(samples):
    all_points = np.concatenate(samples)
    frame = bounds(all_points)
    scale = 80.0 / max(np.ptp(frame, axis=0).max(), 0.25)
    return [(p - frame.mean(0)) * scale for p in samples]


def estimate_ties(samples):
    return {(a, b): cross for a, b, cross, _ in connections(samples)}


def structure_delta(before, after):
    a = estimate_ties(before)
    b = estimate_ties(after)
    cross = sum(b.get(key, False) and not a.get(key, False) for key in b)
    lost = sum(k not in b for k in a)
    self_new = sum(
        max(0, self_crossings(y) - self_crossings(x))
        for x, y in zip(before, after, strict=True)
    )
    return {
        "added_crossings": int(cross),
        "missing_relations": int(lost),
        "added_self_crossings": int(self_new),
    }


def evaluate_glyph(engine, row, method, details=False):
    c = row["character"]
    t = engine.structure(c)
    p, notes = engine.glyph(c, method)
    target = paths_of(row)
    first = unify([arc_samples(x, 22) for x in p])
    last = unify([arc_samples(x, 22) for x in target])
    predicted = shape_boxes(t["nodes"], first)
    observed = shape_boxes(t["nodes"], last)
    part = []
    for i, node in enumerate(t["nodes"]):
        if node.kind != "component":
            continue
        a = np.concatenate([first[j] for j in node.indexes])
        b = np.concatenate([last[j] for j in node.indexes])
        shape = chamfer(cdist(anchored(a) * 40, anchored(b) * 40))
        center = float(np.linalg.norm(predicted[i].mean(0) - observed[i].mean(0)))
        span = float(np.abs(dimensions(predicted[i]) - dimensions(observed[i])).mean())
        part.append(
            {
                "node": node.key,
                "element": node.element,
                "depth": node.depth,
                "role": t["roles"][i],
                "known": engine.library.has(node) > 0,
                "local_shape": shape,
                "center_error": center,
                "extent_error": span,
            }
        )
    gaps = []
    for siblings in t["children"]:
        for i, j in combinations(siblings, 2):
            if t["nodes"][i].kind != "component" or t["nodes"][j].kind != "component":
                continue
            delta = t["boxes"][i].mean(0) - t["boxes"][j].mean(0)
            k = int(np.argmax(abs(delta)))
            x, y = (j, i) if delta[k] > 0 else (i, j)
            predicted_gap = predicted[y, 0, k] - predicted[x, 1, k]
            observed_gap = observed[y, 0, k] - observed[x, 1, k]
            gaps.append(abs(float(predicted_gap - observed_gap)))
    source = anchored(np.asarray(row["ink_skeleton"])) * 80.0
    joined = np.concatenate(first)
    share, count = engine.coverage(c)
    result = {
        "sample": row["sample"],
        "writer": row["writer"],
        "character": c,
        "method": method,
        "status": row.get("character_status", "validation"),
        "component_group": "all_known" if share == 1.0 else "has_unknown",
        "known_fraction": share,
        "complexity": complexity(len(first)),
        "strokes": len(first),
        "components": count,
        "depth": max(x.depth for x in t["nodes"] if x.kind != "stroke"),
        "structure": t["structure"],
        "pixel_chamfer": chamfer(cdist(joined, source)),
        "stroke_chamfer": mean(
            chamfer(cdist(a, b)) for a, b in zip(first, last, strict=True)
        ),
        "center_error": float(np.linalg.norm(joined.mean(0) - source.mean(0))),
        "component_local_shape": mean(x["local_shape"] for x in part) if part else None,
        "component_center_error": mean(x["center_error"] for x in part)
        if part
        else None,
        "component_extent_error": mean(x["extent_error"] for x in part)
        if part
        else None,
        "component_gap_error": mean(gaps) if gaps else None,
        "missing_strokes": max(0, len(target) - len(p)),
        "optimization_fraction": notes.get("retained_fraction"),
        **structure_delta(last, first),
    }
    return result, (
        [
            {
                **{k: result[k] for k in ("sample", "character", "method", "writer")},
                **row,
            }
            for row in part
        ]
        if details
        else []
    )


METRICS = (
    "pixel_chamfer",
    "stroke_chamfer",
    "center_error",
    "component_local_shape",
    "component_center_error",
    "component_extent_error",
    "component_gap_error",
    "added_crossings",
    "missing_relations",
    "added_self_crossings",
    "missing_strokes",
)


def summarise(rows, by):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in by)].append(row)
    out = []
    for key, items in sorted(groups.items()):
        agg = {
            k: mean(numbers)
            if (numbers := [r[k] for r in items if r[k] is not None])
            else None
            for k in METRICS
        }
        out.append(
            {
                **dict(zip(by, key, strict=True)),
                "count": len(items),
                "writers": len({r["writer"] for r in items}),
                **agg,
            }
        )
    return out


def validation(study, engine, split):
    keys = {r["id"] for r in split["samples"]["validation"]}
    queries = [r for r in read_sources(study)["validation"] if r["sample"] in keys]
    rows = [evaluate_glyph(engine, r, m)[0] for r in queries for m in METHODS]
    table = summarise(rows, ("complexity", "method"))
    choice = {}
    for size in sorted({r["complexity"] for r in table}):
        if size == "1-5":
            choice[size] = "a"
            continue
        options = [r for r in table if r["complexity"] == size]
        baseline = next(r for r in options if r["method"] == "a")
        good = [
            r
            for r in options
            if r["pixel_chamfer"] < baseline["pixel_chamfer"] - 0.08
            and r["added_crossings"] <= baseline["added_crossings"] + 0.20
            and r["missing_relations"] <= baseline["missing_relations"] + 0.35
            and r["count"] >= 5
        ]
        choice[size] = (
            min(good, key=lambda r: r["pixel_chamfer"])["method"] if good else "a"
        )
    write_json(
        study.out / "recommendation.json",
        {
            "selection": "validation only, retain A for 1–5 strokes and sparse bins",
            "by_complexity": choice,
            "metrics": table,
        },
    )
    engine.recommendation = choice


def uncertainty(rows, seed):
    control = {r["sample"]: r for r in rows if r["method"] == "a"}
    rng = np.random.default_rng(seed)
    answer = []
    for method in (*METHODS[1:], "auto"):
        authors = defaultdict(list)
        for r in rows:
            if r["method"] == method:
                authors[r["writer"]].append(
                    r["pixel_chamfer"] - control[r["sample"]]["pixel_chamfer"]
                )
        values = list(authors.values())
        boots = [
            mean(
                x
                for i in rng.integers(len(values), size=len(values))
                for x in values[i]
            )
            for _ in range(1500)
        ]
        answer.append(
            {
                "method": method,
                "writers": len(values),
                "mean_delta": mean(v for x in values for v in x),
                "interval_95": [float(x) for x in np.quantile(boots, [0.025, 0.975])],
            }
        )
    return answer


def run(study):
    engine = Engine(study)
    split = read_json(study.out / "split.json")
    validation(study, engine, split)
    query = read_pack(study.out / "test.json.gz")
    all_rows = []
    parts = []
    for i, r in enumerate(query):
        for m in (*METHODS, "auto"):
            row, detail = evaluate_glyph(engine, r, m, True)
            all_rows.append(row)
            parts.extend(detail)
        if (i + 1) % 25 == 0:
            print("held-out", i + 1, len(query), flush=True)
    export_csv(study.out / "characters.csv", all_rows)
    export_csv(study.out / "components.csv", parts)
    table = summarise(all_rows, ("method",))
    bins = summarise(all_rows, ("method", "complexity"))
    groups = summarise(all_rows, ("method", "status", "component_group"))
    export_csv(study.out / "methods.csv", table)
    export_csv(study.out / "complexity.csv", bins)
    export_csv(study.out / "coverage-cohorts.csv", groups)
    review = crop_review()
    reviewed = set(review["reviewed"])
    rejected = set(review["rejected"])
    verified = [
        row
        for row in all_rows
        if row["sample"].startswith("ingcrowd/")
        or (row["sample"] in reviewed and row["sample"] not in rejected)
    ]
    export_csv(study.out / "reviewed-methods.csv", summarise(verified, ("method",)))
    export_csv(
        study.out / "reviewed-complexity.csv",
        summarise(verified, ("method", "complexity")),
    )
    write_json(study.out / "crop-review.json", review)
    budgets = []
    available = read_pack(study.out / "model.json.gz")["budgets"]
    for key in sorted(available, key=int):
        fit = engine if int(key) == engine.full else Engine(study, int(key))
        for m in ("a", "c", "d"):
            values = [
                evaluate_glyph(fit, r, m)[0]
                for r in query
                if r["character_status"] == "unseen"
            ]
            budgets.extend(
                {"budget": int(key), **x}
                for x in summarise(values, ("method", "complexity"))
            )
    export_csv(study.out / "budgets.csv", budgets)
    write_json(
        study.out / "report.json",
        {
            "methods": table,
            "complexity": bins,
            "groups": groups,
            "paired_uncertainty": uncertainty(all_rows, study.spec["seed"]),
            "reviewed_methods": summarise(verified, ("method",)),
            "reviewed_uncertainty": uncertainty(verified, study.spec["seed"])
            if verified
            else [],
            "held_test_rows": len(query),
            "held_test_characters": len({r["character"] for r in query}),
        },
    )


def audit(study):
    engine = Engine(study)
    records = []
    universe = set()
    roles = set()
    sample_path = study.out / "component-dictionary.json.gz"
    trained = read_pack(sample_path)["entries"]
    writer = defaultdict(set)
    for e in trained:
        writer[e["writer"]].add((e["element"], len(e["strokes"])))
    for index, c in enumerate(engine.gen.plan.repertoire, 1):
        t = engine.structure(c)
        labeled = [
            (i, n)
            for i, n in enumerate(t["nodes"])
            if n.kind == "component" and n.element
        ]
        universe.update(component_key(n) for _, n in labeled)
        roles.update((component_key(n), t["roles"][i]) for i, n in labeled)
        share, count = engine.coverage(c)
        ref = t["samples"]
        edges = connections(ref)
        a, _ = engine.glyph(c, "a")
        d, _ = engine.glyph(c, "d")
        # Use a fixed coarse sample for the exhaustive audit; held-out comparisons also have raster scores.
        reference = [arc_samples(s.cubics, 15) for s in engine.gen.glyphs[c].strokes]
        values = {}
        for method, p in (("a", a), ("d", d)):
            observed = [arc_samples(v, 15) for v in p]
            values.update(
                {
                    f"{method}_{k}": v
                    for k, v in structure_delta(reference, observed).items()
                }
            )
            values.update({f"{method}_missing_strokes": len(ref) - len(p)})
        records.append(
            {
                "character": c,
                "strokes": len(ref),
                "components": count,
                "all_groups": sum(n.kind == "component" for n in t["nodes"]),
                "max_depth": max(n.depth for n in t["nodes"] if n.kind != "stroke"),
                "structure": t["structure"],
                "density": len(ref) * 10000 / float(np.prod(dimensions(t["boxes"][0]))),
                "crosses": sum(r[2] for r in edges),
                "connections": sum(not r[2] for r in edges),
                "learned_components": share,
                "complexity": complexity(len(ref)),
                **values,
            }
        )
        if index % 200 == 0:
            print("joyo", index, flush=True)
    fit_keys = {(r["element"], "component", len(r["strokes"])) for r in trained}
    fit_roles = {
        ((r["element"], "component", len(r["strokes"])), r["role"]) for r in trained
    }
    data = {
        "joyo": len(records),
        "unique_named_component_signatures": len(universe),
        "observed_in_joyo": len(universe & fit_keys),
        "role_signatures": len(roles),
        "observed_roles_in_joyo": len(roles & fit_roles),
        "writers": {w: len(v) for w, v in sorted(writer.items())},
        "type_counts": dict(Counter(r["structure"] for r in records)),
        "totals": {
            k: sum(r[k] for r in records)
            for k in records[0]
            if k.startswith(("a_", "d_"))
        },
    }
    n_metrics = (
        "strokes",
        "components",
        "max_depth",
        "density",
        "crosses",
        "connections",
        "learned_components",
    )
    for method in ("a", "d"):
        data[f"{method}_rank_correlation_with_structure_errors"] = {}
        errors = [
            r[f"{method}_added_crossings"] + r[f"{method}_missing_relations"]
            for r in records
        ]
        for prop in n_metrics:
            rho = spearmanr([r[prop] for r in records], errors).statistic
            data[f"{method}_rank_correlation_with_structure_errors"][prop] = (
                float(rho) if np.isfinite(rho) else None
            )
    export_csv(study.out / "joyo-audit.csv", records)
    write_json(study.out / "coverage.json", data)
    export_csv(
        study.out / "component-observations.csv",
        [
            {"element": n, "strokes": s, "role": r, "observations": x}
            for (n, s, r), x in sorted(
                Counter(
                    (e["element"], len(e["strokes"]), e["role"]) for e in trained
                ).items()
            )
        ],
    )
