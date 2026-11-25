"""Independent component shape and pose models with recursive inference."""

from collections import defaultdict

import numpy as np
from scipy.spatial.distance import cdist

from ..data import digest, write_json
from ..geometry import arc_samples
from ..phase2.data import write_pack
from ..phase24.model import StyleEngine
from ..phase25.common import bounds, cloud
from .corpus import read_sources
from .graph import SAMPLES, graph_edges, train_graph
from .tree import component_key, dimensions, info, placements, shape_boxes


def paths_of(row, field="image_curves"):
    return [np.asarray(p) for p in row[field]]


def vector(points, box):
    return (points - box.mean(0)) / dimensions(box)


def stats(points):
    q = cloud(points, 19)
    box = bounds(q)
    extent = dimensions(box)
    vectors = [cloud([x], 19) for x in points]
    d = []
    for i, a in enumerate(vectors):
        for b in vectors[i + 1 :]:
            gap = float(cdist(a, b).min())
            if gap >= 1.8:
                d.append(gap)
    length = sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in vectors)
    return {
        "aspect": float(extent[0] / extent[1]),
        "center": box.mean(0).tolist(),
        "path_density": float(length / np.prod(extent)),
        "separated_stroke_gap": float(np.median(d)) if d else None,
    }


def acceptable(row):
    truth = np.asarray(row["ink_skeleton"])
    paths = paths_of(row, "curves")
    points = cloud(paths, 20)
    distance = cdist(points, truth)
    precision = float((distance.min(1) < 5.0).mean())
    recall = float((distance.min(0) < 5.0).mean())
    stroke_support = (distance.min(1).reshape(len(paths), 20) < 5.5).mean(1)
    return (
        precision >= 0.66
        and recall >= 0.56
        and np.quantile(stroke_support, 0.15) >= 0.44
    )


def complexity(n):
    return (
        "1-5"
        if n <= 5
        else "6-9"
        if n <= 9
        else "10-13"
        if n <= 13
        else "14-17"
        if n <= 17
        else "18+"
    )


def freeze(study, rows, trees):
    assert not (
        {r["writer"] for r in rows["fit"]} & {r["writer"] for r in rows["test"]}
    )
    forced = set(study.spec["forced_holdout"])
    candidates = defaultdict(set)
    for row in rows["test"]:
        c = row["character"]
        candidates[complexity(len(trees[c]["samples"]))].add(c)
    keys = set()
    rng = np.random.default_rng(study.spec["seed"])
    for found in candidates.values():
        available = sorted(found - forced)
        rng.shuffle(available)
        keys.update(available[: len(available) // 3])
    held = keys | forced
    training = [r for r in rows["fit"] if r["character"] not in held]
    seen = {r["character"] for r in training}
    query = []
    for r in rows["test"]:
        if r["character"] in seen or r["character"] in held:
            query.append(
                {
                    **r,
                    "character_status": "seen" if r["character"] in seen else "unseen",
                }
            )
    val_ids = {r["character"] for r in rows["validation"]} - {
        r["character"] for r in query
    }
    validation = [r for r in rows["validation"] if r["character"] in val_ids]
    if not training or not query or not validation:
        raise ValueError("Insufficient disjoint training, validation or test exemplars")
    return training, validation, query, sorted(held)


def node_targets(tree, curves):
    raw = [arc_samples(p, SAMPLES) for p in curves]
    target = shape_boxes(tree["nodes"], [arc_samples(p, 28) for p in curves])
    positions = placements(tree["nodes"], tree["boxes"], target)
    local = np.zeros((len(tree["nodes"]), 2 * SAMPLES))
    for i, node in enumerate(tree["nodes"]):
        if node.kind == "stroke":
            j = node.indexes[0]
            ref = tree["samples"][j]
            base = np.stack(
                [
                    np.interp(np.linspace(0, 27, SAMPLES), np.arange(28), ref[:, a])
                    for a in (0, 1)
                ],
                axis=1,
            )
            local[i] = (
                vector(raw[j], target[i]) - vector(base, tree["boxes"][i])
            ).ravel()
    return np.c_[positions, local], target


def ridge(items):
    x = np.vstack([r["tree"]["features"] for r in items])
    y = np.vstack([r["target"][:, :4] for r in items])
    weight = np.repeat(
        [r["confidence"] for r in items], [len(r["target"]) for r in items]
    )
    a = np.eye(x.shape[1]) * 14.0
    a[0, 0] = 0.05
    return np.linalg.solve(x.T @ (x * weight[:, None]) + a, x.T @ (y * weight[:, None]))


def train(study):
    gen = study.generator()
    sources = read_sources(study)
    trees = {
        c: info(gen.glyphs[c])
        for c in sorted({r["character"] for rs in sources.values() for r in rs})
    }
    subsets = {
        role: [r for r in rows if acceptable(r)] for role, rows in sources.items()
    }
    fit, val, query, held = freeze(study, subsets, trees)
    split = {
        "seed": study.spec["seed"],
        "held_characters": held,
        "source_candidates": {k: len(v) for k, v in sources.items()},
        "qualified": {k: len(v) for k, v in subsets.items()},
        "samples": {
            k: [
                {"id": r["sample"], "writer": r["writer"], "character": r["character"]}
                for r in v
            ]
            for k, v in (("fit", fit), ("validation", val), ("test", query))
        },
    }
    write_json(study.out / "split.json", split)
    write_pack(study.out / "fit.json.gz", fit)
    write_pack(study.out / "test.json.gz", query)
    for t in trees.values():
        t["edges"] = graph_edges(t)
    prepared = {}
    dictionary = []
    for label, rs in (("fit", fit), ("validation", val)):
        group = []
        for row in rs:
            t = trees[row["character"]]
            curves = paths_of(row)
            target, boxes = node_targets(t, curves)
            group.append(
                {
                    "tree": t,
                    "edges": t["edges"],
                    "confidence": row["confidence"],
                    "target": target,
                }
            )
            if label == "fit":
                for i, n in enumerate(t["nodes"]):
                    key = component_key(n)
                    if not key or n.kind == "stroke":
                        continue
                    shape = [curves[j] for j in n.indexes]
                    dictionary.append(
                        {
                            "sample": row["sample"],
                            "writer": row["writer"],
                            "character": row["character"],
                            "node": n.key,
                            "element": n.element,
                            "parent": t["nodes"][n.parent].element
                            if n.parent >= 0
                            else None,
                            "depth": n.depth,
                            "role": t["roles"][i],
                            "strokes": list(n.indexes),
                            "confidence": row["confidence"],
                            "placement": target[i, :4].tolist(),
                            "shape": stats(shape),
                            "reference_box": t["boxes"][i].tolist(),
                            "observed_box": boxes[i].tolist(),
                            "source_page": row["source_page"],
                            "source_kind": row["source_kind"],
                            "license": row["license"],
                            "original_polygon": row["original_polygon"],
                            "photo_sha256": row.get("image_sha256"),
                        }
                    )
        prepared[label] = group
    write_pack(
        study.out / "component-dictionary.json.gz",
        {
            "representation": "ordered scan-inferred Bezier strokes indexed into fit.json.gz",
            "entries": dictionary,
        },
    )
    profiles = {}
    chars = sorted({r["character"] for r in fit})
    ordered = list(np.random.default_rng(study.spec["seed"]).permutation(chars))
    budgets = sorted({min(40, len(chars)), min(80, len(chars)), len(chars)})
    for budget in budgets:
        selected = {str(c) for c in ordered[:budget]}
        rows = [r for r in fit if r["character"] in selected]
        profile = StyleEngine(gen).train(
            rows, [], {"writer_id": "phase28_matched_pool"}, study.spec["seed"]
        )
        local = [
            x
            for x, r in zip(prepared["fit"], fit, strict=True)
            if r["character"] in selected
        ]
        profiles[str(budget)] = {
            "profile": profile,
            "pose": ridge(local).tolist(),
            "characters": sorted(selected),
        }
        print("budget", budget, len(rows), flush=True)
    neural = train_graph(prepared["fit"], prepared["validation"], study.spec["seed"])
    write_pack(
        study.out / "model.json.gz",
        {
            "budgets": profiles,
            "full_budget": len(chars),
            "graph": neural,
            "seed": study.spec["seed"],
            "fit_sha256": digest(study.out / "fit.json.gz"),
            "legacy_sha256": gen.model_hash,
        },
    )
