"""Fit the shared prior, writer profiles, and matched Phase 2.8 controls."""

from collections import Counter, defaultdict
from functools import cache

from ..data import digest, read_json, write_json
from ..phase2.data import write_pack
from ..phase24.model import StyleEngine
from ..phase28.graph import graph_edges, train_graph
from ..phase28.model import node_targets, paths_of, ridge
from ..phase28.tree import info
from ..stroke_evaluate import export_csv
from . import layout
from .corpus import partitions
from .parts import observations


def train(study):
    rows, support, sources, held, old_count = partitions(study)
    gen = study.generator()
    # Query ink is written separately and never read by the inference engine.
    write_pack(
        study.out / "query.json.gz",
        {"validation": rows["validation"], "test": rows["test"]},
    )
    write_pack(study.out / "fit.json.gz", rows["fit"])
    support_rows = support["validation"] + support["test"]
    write_pack(study.out / "support.json.gz", support_rows)
    networks = {}
    account = {}
    for name, records in (
        rows | {f"{k}_support": v for k, v in support.items()}
    ).items():
        account[name] = [
            {
                "sample": r["sample"],
                "writer": r["writer"],
                "character": r["character"],
                "page": r["source_page"],
                "license": r["license"],
            }
            for r in records
        ]
    manifest = read_json(study.out / "extra/sources/manifest.json")
    pages = study.role_pages()
    write_json(
        study.out / "split.json",
        {
            "samples": account,
            "held_characters": sorted(held),
            "phase28_fit_crops": old_count,
            "extra_candidates": {k: len(v) for k, v in sources.items()},
            "added_sources": {
                key: {
                    "role": role,
                    "writer": manifest["pages"][key]["writer"],
                    "sha256": manifest["pages"][key]["sha256"],
                    "tool": manifest["pages"][key]["tool"],
                }
                for key, role in pages.items()
            },
        },
    )

    class Catalog:
        @staticmethod
        @cache
        def structure(c):
            return info(gen.glyphs[c])

    catalog = Catalog()
    observed = list(observations(rows["fit"], catalog))
    adapted = list(observations(support_rows, catalog))
    population = layout.fit(observed)
    residual = layout.preferences(population, observed + adapted)
    write_pack(
        study.out / "components.json.gz", {"population": observed, "support": adapted}
    )
    print(
        "Relative geometry and handwriting examples fitted",
        len(observed),
        len(adapted),
        flush=True,
    )
    by_writer = defaultdict(list)
    for r in rows["fit"] + support_rows:
        by_writer[r["writer"]].append(r)
    styler = StyleEngine(gen)
    profiles = {}
    seed = study.spec["seed"]
    for writer, records in by_writer.items():
        if len(records) >= 3:
            profiles[writer] = styler.train(records, [], {"writer_id": writer}, seed)
    profile = styler.train(rows["fit"], [], {"writer_id": "phase29_matched_pool"}, seed)
    print("Matched deformation profiles fitted", len(profiles), flush=True)
    for group in ("fit", "validation"):
        prepared = []
        for row in rows[group]:
            target_tree = catalog.structure(row["character"])
            if "edges" not in target_tree:
                target_tree["edges"] = graph_edges(target_tree)
            target, _ = node_targets(target_tree, paths_of(row))
            prepared.append(
                {
                    "tree": target_tree,
                    "edges": target_tree["edges"],
                    "target": target,
                    "confidence": row["confidence"],
                }
            )
        networks[group] = prepared
    old_pose = ridge(networks["fit"]).tolist()
    model = {
        "population": population,
        "writer_pose": residual,
        "baseline": profile,
        "writer_controls": profiles,
        "legacy_pose": old_pose,
        "legacy_sha256": gen.model_hash,
        "sha256": {
            f: digest(study.out / f)
            for f in ("fit.json.gz", "support.json.gz", "components.json.gz")
        },
    }
    graph = train_graph(networks["fit"], networks["validation"], seed)
    model["graph"] = graph
    write_pack(study.out / "model.json.gz", model)
    print("Matched GNN fitted. Best epoch", graph["validation_epoch"], flush=True)

    coverage = defaultdict(Counter)
    occurrences = defaultdict(set)
    old = {r["sample"] for r in rows["fit"][:old_count]}
    adaptation_ids = {r["sample"] for r in support_rows}
    for entry in observed + adapted:
        if entry["kind"] != "component" or not entry["element"]:
            continue
        tag = entry["label"], entry["role"]
        cohort = (
            "previous_population"
            if entry["sample"] in old
            else "writer_support"
            if entry["sample"] in adaptation_ids
            else "additional_population"
        )
        coverage[tag][cohort] += 1
        occurrences[(tag, entry["writer"])].add(entry["character"])
    table = [
        {
            "component": tag[0],
            "role": tag[1],
            "old": n["previous_population"],
            "extra": n["additional_population"],
            "adaptation": n["writer_support"],
            "writers_with_distinct_glyphs": sum(
                len(seen) >= 2 for (key, _), seen in occurrences.items() if key == tag
            ),
        }
        for tag, n in sorted(coverage.items())
    ]
    export_csv(study.out / "observations.csv", table)
