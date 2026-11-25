"""Evaluate style transfer, writer recognition and layout without inference reading query ink."""

from collections import defaultdict
from itertools import combinations
from statistics import mean
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist

from ..data import write_json
from ..geometry import arc_samples
from ..phase2.data import read_pack
from ..phase23.geometry import polyline
from ..phase27.shape import anchored
from ..phase28.evaluate import evaluate_glyph, unify
from ..phase28.inference import data_points
from ..phase28.model import paths_of
from ..phase28.tree import shape_boxes
from ..stroke_evaluate import export_csv
from ..stroke_metrics import chamfer
from . import POLICIES, layout
from .parts import describe, feature_metrics

METHODS = tuple("abcdefg")


def group(rows, labels):
    by = defaultdict(list)
    for row in rows:
        by[tuple(row[x] for x in labels)].append(row)
    result = []
    omit = {*labels, "strokes", "components", "depth"}
    for sort, items in sorted(by.items()):
        keys = sorted(
            {
                k
                for item in items
                for k, v in item.items()
                if isinstance(v, (int, float)) and k not in omit
            }
        )
        result.append(
            {
                **dict(zip(labels, sort, strict=True)),
                "count": len(items),
                "writers": len({r["writer"] for r in items}),
                **{k: mean(r[k] for r in items if r.get(k) is not None) for k in keys},
            }
        )
    return result


def relative_error(tree, actual, drawn):
    width, area, ratios, clearances = [], [], [], []
    for i, node in enumerate(tree["nodes"]):
        if node.kind != "component":
            continue
        j = node.parent
        spans = [
            (np.ptp(box[i], axis=0) + 0.01) / (np.ptp(box[j], axis=0) + 0.01)
            for box in (actual, drawn)
        ]
        width.append(np.abs(spans[0] - spans[1]).mean())
        area.append(abs(np.prod(spans[0]) - np.prod(spans[1])))
    for family in tree["children"]:
        components = [i for i in family if tree["nodes"][i].kind == "component"]
        for a, b in combinations(components, 2):
            j = tree["nodes"][a].parent
            margin = []
            for boxes in (actual, drawn):
                scale = np.ptp(boxes[j], axis=0) + 0.01
                extent = np.ptp(boxes, axis=1) + 0.01
                margin.append(
                    (
                        np.log(extent[a] / extent[b]),
                        (
                            np.maximum(boxes[a, 0], boxes[b, 0])
                            - np.minimum(boxes[a, 1], boxes[b, 1])
                        )
                        / scale,
                    )
                )
            ratios.append(np.abs(margin[0][0] - margin[1][0]).mean())
            clearances.append(np.abs(margin[0][1] - margin[1][1]).mean())
    return {
        k: float(mean(v)) if v else None
        for k, v in (
            ("parent_span_error", width),
            ("occupied_area_error", area),
            ("sibling_log_ratio_error", ratios),
            ("sibling_clearance_error", clearances),
        )
    }


def measure(engine, row, method, writer, **kwargs):
    char = row["character"]
    p, note = engine.glyph(char, method, writer, **kwargs)
    proxy = SimpleNamespace(
        structure=engine.structure,
        glyph=lambda *_: (p, note),
        library=engine.library,
        coverage=engine.coverage,
    )
    result, _ = evaluate_glyph(proxy, row, method)
    tree = engine.structure(char)
    to_boxes = lambda paths: shape_boxes(
        tree["nodes"], [arc_samples(x, 21) for x in paths]
    )
    result.update(relative_error(tree, to_boxes(paths_of(row)), to_boxes(p)))
    result["adapted"] = "writer_support" if writer else "population"
    result["fallback_fraction"] = note.get("fallback_strokes", 0) / len(p)
    result["retained_fraction"] = note.get("retained_fraction", 1.0)
    return result


def choose(study, engine, rows):
    cohort = [
        (r, r["writer"]) for r in rows if r["writer"] in engine.model["writer_controls"]
    ]
    by_policy = []
    for policy in POLICIES:
        vals = [measure(engine, r, "c", w, policy=policy) for r, w in cohort]
        by_policy.append({"policy": policy, **group(vals, ["method"])[0]})
    policy = min(by_policy, key=lambda r: r["component_local_shape"])["policy"]
    trials = []
    for method in METHODS:
        params = {"policy": policy}
        scores = [measure(engine, r, method, w, **params) for r, w in cohort]
        trials.extend(group(scores, ["method"]))
    baseline = next(row for row in trials if row["method"] == "a")
    admissible = [
        row
        for row in trials
        if row["method"] in "bcdef"
        and row["pixel_chamfer"] <= baseline["pixel_chamfer"] - 0.06
        and row["component_local_shape"] <= baseline["component_local_shape"]
        and row["added_crossings"] <= baseline["added_crossings"] + 0.2
        and row.get("sibling_log_ratio_error", 1.0)
        <= baseline.get("sibling_log_ratio_error", 1.0)
    ]
    selected = (
        min(admissible, key=lambda x: x["pixel_chamfer"])["method"]
        if admissible
        else "a"
    )
    result = {
        "method": selected,
        "policy": policy,
        "validation": trials,
        "shape_policies": by_policy,
    }
    write_json(study.out / "selection.json", result)
    engine.options = result
    return result


def own_groups(engine):
    by = defaultdict(lambda: defaultdict(set))
    for e in engine.population_items + engine.support_items:
        if e["kind"] == "component" and e["label"]:
            by[e["label"]][e["writer"]].add(e["character"])
    return by


def local_distance(paths, box, target):
    shape = describe(paths, box)
    truth = feature_metrics(target)
    g = np.linalg.norm(feature_metrics(shape) - truth) / np.sqrt(len(truth))
    d = chamfer(cdist(shape.reshape(-1, 2), target.reshape(-1, 2))) * 40
    return float(d), float(g)


def same_component(engine, row, by):
    char, writer = row["character"], row["writer"]
    if row["character_status"] != "unseen":
        return []
    tree = engine.structure(char)
    nodes = tree["nodes"]
    real = paths_of(row)
    actual = shape_boxes(nodes, [arc_samples(s, 21) for s in real])
    rivals = {r["writer"] for r in engine.population}
    test_parts = []
    for i, node in enumerate(nodes):
        if node.kind != "component" or not node.element:
            continue
        authors = by[layout.key(node)]
        if len(authors.get(writer, set()) - {char}) < 2:
            continue
        opponents = sorted(
            (
                p
                for p in authors
                if p in rivals and p != writer and len(authors[p] - {char}) >= 2
            ),
            key=lambda p: (-len(authors[p]), p),
        )
        if not opponents:
            continue
        test_parts.append((i, node, opponents[0]))
    result = []
    for method in METHODS:
        for i, node, rival in test_parts:
            target = describe([real[j] for j in node.indexes], actual[i])

            def obtain(person, method=method, node=node, target=target):
                paths, _ = engine.glyph(char, method, person)
                segment = [paths[j] for j in node.indexes]
                box = shape_boxes([node], [arc_samples(s, 21) for s in paths])[0]
                return local_distance(segment, box, target)

            own, features = obtain(writer)
            other, other_features = obtain(rival)
            pooled, _ = obtain(None)
            result.append(
                {
                    "method": method,
                    "sample": row["sample"],
                    "writer": writer,
                    "other_writer": rival,
                    "character": char,
                    "element": node.element,
                    "role": tree["roles"][i],
                    "own_shape": own,
                    "rival_shape": other,
                    "pooled_shape": pooled,
                    "gain_vs_pooled": pooled - own,
                    "shape_features": features,
                    "rival_features": other_features,
                    "identification": float(own < other - 1e-8)
                    + 0.5 * float(abs(own - other) <= 1e-8),
                }
            )
    return result


def stages(engine, row, writer):
    c = row["character"]
    tree = engine.structure(c)
    nodes = tree["nodes"]
    b, trace = engine.glyph(c, "b", writer)
    old = engine.controls(writer)
    boxes = np.asarray(trace["planned_boxes"])
    f, fixed = engine.glyph(c, "f", writer)
    fbox = np.asarray(fixed["planned_boxes"])
    pre, _ = engine.assemble(
        c,
        tree,
        layout.context(tree),
        fbox,
        engine.bank(writer),
        b,
        writer,
        engine.options.get("policy", "example"),
    )
    target = paths_of(row)
    actual = shape_boxes(nodes, [arc_samples(p, 21) for p in target])
    coordinates = tree["samples"]
    ids = {r["sample"]: r for r in engine.records}
    results = []
    for i, node in enumerate(nodes):
        if node.kind != "component" or node.key not in trace["routes"]:
            continue
        donor = trace["routes"][node.key].get("sample")
        if not donor:
            continue
        selected = old.library.choose(tree, i, writer)
        if not selected:
            continue
        shortlist, _ = selected
        first = shortlist[0][6]
        mixed = 0.72 * first + 0.28 * np.mean([x[6] for x in shortlist], axis=0)
        final = [b[j] for j in node.indexes]
        after = [f[j] for j in node.indexes]
        before = [pre[j] for j in node.indexes]
        truth = describe([target[j] for j in node.indexes], actual[i])

        def cloud(paths):
            return np.concatenate(unify([arc_samples(p, 15) for p in paths]))

        def aspect(box):
            size = np.maximum(np.ptp(box, axis=0), 0.1)
            return np.log(size[0] / size[1])

        ref = np.concatenate([coordinates[j] for j in node.indexes])
        shape = cloud(final)
        donor_row = ids[donor]
        donor_tree = engine.structure(donor_row["character"])
        donor_node = next(n for n in donor_tree["nodes"] if n.key == shortlist[0][3])
        donor_curves = paths_of(donor_row)
        donor_points = np.concatenate(
            [arc_samples(donor_curves[j], 21) for j in donor_node.indexes]
        )
        native_box = np.stack((donor_points.min(0), donor_points.max(0)))
        fitted_donor = [polyline(p, smooth=True) for p in data_points(first, boxes[i])]
        destination = truth.reshape(-1, 2) * 80

        results.append(
            {
                "sample": row["sample"],
                "writer": row["writer"],
                "character": c,
                "element": node.element,
                "donor": donor,
                "donors_averaged": len(shortlist),
                "averaging_rms": float(np.sqrt(np.mean((mixed - first) ** 2))),
                "native_aspect": float(aspect(native_box)),
                "planned_aspect": float(aspect(boxes[i])),
                "observed_aspect": float(aspect(actual[i])),
                "donor_aspect_delta_after_renormalization": float(
                    abs(aspect(native_box) - aspect(boxes[i]))
                ),
                "unaveraged_to_real": chamfer(cdist(cloud(fitted_donor), destination)),
                "reference_aspect_error": float(
                    abs(aspect(tree["boxes"][i]) - aspect(actual[i]))
                ),
                "phase28_planned_aspect_error": float(
                    abs(aspect(boxes[i]) - aspect(actual[i]))
                ),
                "phase29_planned_aspect_error": float(
                    abs(aspect(fbox[i]) - aspect(actual[i]))
                ),
                "phase28_to_reference": chamfer(cdist(shape, anchored(ref) * 80)),
                "phase28_to_real": chamfer(cdist(shape, destination)),
                "phase29_pre_to_real": chamfer(
                    cdist(cloud(before), truth.reshape(-1, 2) * 80)
                ),
                "phase29_post_to_real": chamfer(
                    cdist(cloud(after), truth.reshape(-1, 2) * 80)
                ),
                "phase29_retention": fixed["retained_fraction"],
            }
        )
    return results


def evaluate(study, engine):
    query = read_pack(study.out / "query.json.gz")
    select = choose(study, engine, query["validation"])
    print("Validation selected", select["method"], select["policy"], flush=True)
    adapted = {r["writer"] for r in engine.support}
    by = own_groups(engine)
    rows, comparisons, influence, anchors = [], [], [], []
    for i, r in enumerate(query["test"], 1):
        writer = r["writer"] if r["writer"] in adapted else None
        rows.extend(measure(engine, r, m, writer) for m in METHODS)
        comparisons.extend(same_component(engine, r, by))
        if r["character_status"] == "unseen":
            for alpha in (0.0, 0.33, 0.67, 1.0):
                anchors.append(
                    {**measure(engine, r, "e", writer, anchor=alpha), "anchor": alpha}
                )
        if i % 2 == 0:
            influence.extend(stages(engine, r, writer))
        if i % 25 == 0:
            print("held-out", i, len(query["test"]), flush=True)
    outputs = {
        "characters": rows,
        "methods": group(rows, ["method"]),
        "complexity": group(rows, ["method", "complexity"]),
        "adapted": group(rows, ["method", "adapted", "status"]),
        "component-transfer": comparisons,
        "writer-identification": group(comparisons, ["method"]),
        "anchors": group(anchors, ["method", "anchor"]),
        "stages": influence,
    }
    for name, data in outputs.items():
        export_csv(study.out / f"{name}.csv", data)
    write_json(
        study.out / "report.json",
        {
            "queries": len(query["test"]),
            "query_writers": len({r["writer"] for r in query["test"]}),
            "unknown_queries": sum(
                r["character_status"] == "unseen" for r in query["test"]
            ),
            "choice": select,
            "methods": outputs["methods"],
            "writer_identification": outputs["writer-identification"],
            "anchor": outputs["anchors"],
            "stage_summary": group(influence, []),
        },
    )
