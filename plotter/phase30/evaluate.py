"""Paired stage diagnostics and same-writer observation budgets."""

from collections import Counter, defaultdict
from functools import cache
from itertools import combinations
from statistics import mean

import numpy as np

from ..data import digest, write_json
from ..phase2.data import read_pack
from ..phase28.evaluate import structure_delta, unify
from ..phase28.model import paths_of
from ..phase28.tree import shape_boxes
from ..phase29 import layout
from ..phase29.audit import select_prompts
from ..phase29.evaluate import relative_error
from ..stroke_evaluate import export_csv
from .corpus import audit_split, by_writer, read_csv
from .data_checks import write_extraction_contrast
from .engine import TRIALS, Analysis
from .metrics import describe, errors, measurements, resample, sample
from .paragraph import paragraphs
from .visuals import budget_plot, case_data, gallery


def coverage(items):
    groups = defaultdict(lambda: defaultdict(set))
    for e in items:
        if e["label"] and "shape" in e:
            groups[e["label"]][e["writer"]].add(e["character"])
    return groups


def population_count(groups, label, char):
    return len(set().union(*groups[label].values()) - {char})


def author_count(groups, label, author, char):
    return len(groups[label].get(author, set()) - {char})


def values(features, prefix):
    result = {}
    for name, value in measurements(features).items():
        if isinstance(value, list):
            result[prefix + name + "_x"], result[prefix + name + "_y"] = value
        else:
            result[prefix + name] = value
    return result


def compare(features, target, rival=None):
    own = errors(features, target)
    out = {"own_" + name: value for name, value in own.items()}
    if rival is not None:
        other = errors(rival, target)
        out.update({"rival_" + k: v for k, v in other.items()})
        out.update(
            {
                "margin_" + k: other[k] - v
                for k, v in own.items()
                if v is not None and other[k] is not None
            }
        )
        d = out["margin_chamfer"]
        out["paired_win"] = 0.5 if abs(d) < 1e-8 else float(d > 0)
    return out


def component_rows(engine, info, stage, row, draws, references, groups, rival):
    char, writer = row["character"], row["writer"]
    tree = engine.structure(char)
    cur, note = draws[0]
    other, other_note = draws[1]
    result = []
    boxes = shape_boxes(tree["nodes"], cur)
    targets = shape_boxes(tree["nodes"], references)
    for i, node in enumerate(tree["nodes"]):
        if node.kind != "component" or not node.element:
            continue
        label = layout.key(node)
        root = {
            **info,
            "node": node.key,
            "component": label,
            "element": node.element,
            "role": tree["roles"][i],
            "population_known": bool(population_count(groups[0], label, char)),
            "support_distinct": author_count(groups[1], label, writer, char),
            "rival_support_distinct": author_count(groups[1], label, rival, char),
        }
        paired = (
            other is not None
            and min(root["support_distinct"], root["rival_support_distinct"]) >= 2
        )
        target = describe([references[j] for j in node.indexes])
        own = describe([cur[j] for j in node.indexes])
        opponent = describe([other[j] for j in node.indexes]) if paired else None
        route = note.get("routes", {}).get(node.key, {})
        measured = layout.pose(boxes[i], boxes[node.parent])
        expected = layout.pose(targets[i], targets[node.parent])
        result.append(
            {
                **root,
                "stage": stage,
                "route": route.get("route"),
                **compare(own, target, opponent),
                **values(own, "value_"),
                **values(target, "target_"),
                "relative_center_error": float(
                    np.linalg.norm(measured[:2] - expected[:2])
                ),
                "relative_span_error": float(
                    np.abs(measured[2:] - expected[2:]).mean()
                ),
            }
        )
        if stage != "pre_repair" or "native_points" not in route:
            continue
        other_route = other_note.get("routes", {}).get(node.key, {})
        stages = [
            ("native_donor", "raw"),
            ("normalized_donor", "donor"),
            ("aggregated", "native_points"),
            ("placed_points", "placed_points"),
        ]
        donor_aspect = describe(resample(route["donor"]))["aspect"]
        for label_stage, field in stages:
            path = route[field]
            rival_path = other_route.get(field)
            a = describe(resample(path))
            b = (
                describe(resample(rival_path))
                if paired and rival_path is not None
                else None
            )
            result.append(
                {
                    **root,
                    "stage": label_stage,
                    "route": route.get("route"),
                    **compare(a, target, b),
                    **values(a, "value_"),
                    **values(target, "target_"),
                    "change_aspect_from_donor": abs(a["aspect"] - donor_aspect),
                }
            )
    return result


def traced_paths(engine, char, stage, writer, donors, raw_donor):
    paths, note = engine.trial(char, stage, writer)
    if stage == "pre_repair":
        routes = {
            key: (
                {
                    **route,
                    "donor": donors[route["sample"], route["source_node"]],
                    "raw": raw_donor(route["sample"], route["source_node"]),
                }
                if "native_points" in route
                else route
            )
            for key, route in note["routes"].items()
        }
        note = {**note, "routes": routes}
    return sample(paths), note


def summarize(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    out = []
    for group, items in sorted(groups.items()):
        values = defaultdict(list)
        for item in items:
            for key, value in item.items():
                if (
                    key not in keys
                    and key
                    not in {"confidence", "support_distinct", "rival_support_distinct"}
                    and type(value) in (int, float)
                ):
                    values[key].append(value)
        out.append(
            {
                **dict(zip(keys, group, strict=True)),
                "count": len(items),
                "writers": len({r["writer"] for r in items}),
                **{key: round(mean(v), 7) for key, v in values.items()},
                "paired_count": len(
                    values.get("paired_win", values.get("delta_margin_chamfer", ()))
                ),
            }
        )
    return out


def nested_support(records, seed, schedule):
    grouped = defaultdict(list)
    for row in sorted(records, key=lambda r: r["sample"]):
        grouped[row["character"]].append(row)
    rng = np.random.default_rng(seed)
    keys = sorted(grouped)
    rng.shuffle(keys)
    for rows in grouped.values():
        rng.shuffle(rows)
    if schedule == "repeats_first":
        keys.sort(key=lambda c: -len(grouped[c]))
        return [r for c in keys for r in grouped[c]]
    return [
        grouped[c][i]
        for i in range(max(map(len, grouped.values())))
        for c in keys
        if i < len(grouped[c])
    ]


def budget_trials(engine, queries, spec):
    by_author = by_writer(engine.support)
    eval_rows = [
        r
        for r in queries
        if r["character"] not in engine.trained_characters and r["writer"] in by_author
    ]
    targets = {
        r["sample"]: describe([np.asarray(r["ink_skeleton"])], skeleton=True)
        for r in eval_rows
    }
    rows = []
    budgets = sorted(set(spec["budgets"]))
    for replicate in range(spec["replicates"]):
        for schedule in ("diverse_first", "repeats_first"):
            print(
                f"Support budgets: {schedule}, repeat {replicate + 1}/{spec['replicates']}",
                flush=True,
            )
            order = {
                w: nested_support(by_author[w], spec["seed"] + replicate, schedule)
                for w in sorted({r["writer"] for r in eval_rows})
            }
            for budget in budgets + ["full"]:
                chosen = {
                    w: rs if budget == "full" else rs[:budget]
                    for w, rs in order.items()
                }
                adapted = engine.with_support([r for rs in chosen.values() for r in rs])
                distinct = {
                    w: len({r["character"] for r in rs}) for w, rs in chosen.items()
                }
                for row in eval_rows:
                    char, writer = row["character"], row["writer"]
                    rival = next(w for w in order if w != writer)
                    for stage in ("hierarchical", "repaired"):
                        paths, _ = adapted.trial(char, stage, writer)
                        other, _ = adapted.trial(char, stage, rival)
                        scores = compare(
                            describe(sample(paths)),
                            targets[row["sample"]],
                            describe(sample(other)),
                        )
                        rows.append(
                            {
                                "replicate": str(replicate),
                                "schedule": schedule,
                                "budget": str(budget),
                                "stage": stage,
                                "writer": writer,
                                "sample": row["sample"],
                                "character": char,
                                "instances": len(chosen[writer]),
                                "distinct_characters": distinct[writer],
                                "own_chamfer": scores["own_chamfer"],
                                "margin_chamfer": scores["margin_chamfer"],
                                "paired_win": scores["paired_win"],
                            }
                        )
                adapted.glyph.cache_clear()
                adapted.bank.cache_clear()
                adapted.controls.cache_clear()
    return rows


def paired_transitions(rows, keys, edges):
    by_stage = defaultdict(dict)
    for row in rows:
        by_stage[row["stage"]][tuple(row[k] for k in keys)] = row
    result = []
    for before, after in edges:
        for key in sorted(by_stage[before].keys() & by_stage[after].keys()):
            a, b = by_stage[before][key], by_stage[after][key]
            differences = {
                "delta_" + metric: b[metric] - value
                for metric, value in a.items()
                if metric.startswith(
                    ("own_", "margin_", "value_aspect", "added_", "missing_")
                )
                and type(value) in (int, float)
                and type(b.get(metric)) in (int, float)
                and not metric.endswith(("_x", "_y"))
            }
            result.append(
                {
                    **{k: a[k] for k in (*keys, "fold", "writer", "page")},
                    "from": before,
                    "to": after,
                    **differences,
                    "worsened": float(b["own_chamfer"] > a["own_chamfer"] + 1e-8),
                }
            )
    return result


def historical_subset(study, queries):
    ids = {r["sample"] for r in queries}
    metrics = ("pixel_chamfer", "sibling_log_ratio_error", "added_crossings")
    rows = []
    for record in read_csv(study.previous / "characters.csv"):
        if record["sample"] not in ids:
            continue
        rows.append(
            {
                "method": record["method"],
                "writer": record["writer"],
                **{k: float(record[k]) for k in metrics if record[k]},
            }
        )
    return summarize(rows, ("method",))


def observation_data(engine):
    rows, repeats = [], []
    for writer, entries in by_writer(engine.support).items():
        chars = Counter(r["character"] for r in entries)
        items = [
            e
            for e in engine.support_items
            if e["writer"] == writer and e["kind"] == "component" and e["label"]
        ]
        groups = coverage(items)
        rows.append(
            {
                "writer": writer,
                "instances": len(entries),
                "characters": len(chars),
                "repeated_characters": sum(n >= 2 for n in chars.values()),
                "extra_repetitions": len(entries) - len(chars),
                "components": len(groups),
                "components_in_multiple_characters": sum(
                    len(g[writer]) >= 2 for g in groups.values()
                ),
            }
        )
        by_char = defaultdict(list)
        for r in entries:
            by_char[r["character"]].append(r)
        for char, rs in by_char.items():
            for a, b in combinations(rs, 2):
                f, g = (
                    describe([np.asarray(r["ink_skeleton"])], skeleton=True)
                    for r in (a, b)
                )
                repeats.append(
                    {
                        "writer": writer,
                        "character": char,
                        "first": a["sample"],
                        "second": b["sample"],
                        "same_page": a["source_page"] == b["source_page"],
                        **errors(f, g),
                    }
                )
    return rows, repeats


def prompts(engine):
    vocabulary = {}
    for c in engine.gen.plan.repertoire:
        tree = engine.structure(c)
        _, roles, _ = layout.context(tree)
        vocabulary[c] = {
            layout.key(n) + "|" + roles[j]
            for j, n in enumerate(tree["nodes"])
            if n.kind == "component" and n.element
        }
    pop = Counter(
        e["context_key"] for e in engine.population_items if e["kind"] == "component"
    )
    result = select_prompts(engine, vocabulary, pop, Counter())
    selected = [r["character"] for r in result["glyphs"]]
    selected_roles = Counter(role for char in selected for role in vocabulary[char])
    # Pick complementary characters for second contexts, excluding the first-pass glyphs.
    second = []
    remaining = set(selected_roles)
    for _ in range(20):
        choices = sorted(set(vocabulary) - set(selected) - set(second))
        best = max(
            choices,
            key=lambda c: sum(
                1 / (1 + selected_roles[x]) for x in vocabulary[c] & remaining
            ),
        )
        fresh = vocabulary[best] & remaining
        if not fresh:
            break
        second.append(best)
        remaining -= fresh
    result["second_context_lines"] = [
        "".join(second[i : i + 10]) for i in range(0, len(second), 10)
    ]
    result["repeat_line"] = "".join(selected[:10])
    result["second_context_coverage"] = len(selected_roles) - len(remaining)
    return result


def evaluate(study):
    source = study.out / "query.json.gz"
    queries = read_pack(source)
    audit_split(
        study.split,
        read_pack(study.previous / "fit.json.gz"),
        read_pack(study.previous / "support.json.gz"),
        queries,
    )
    for fold, declared in study.declared_queries().items():
        if {r["sample"] for r in queries[fold]} != {r["sample"] for r in declared}:
            raise ValueError(f"Incomplete query partition: {fold}")
    base = Analysis(study)
    engine = base.with_support(base.support)
    groups = coverage(engine.population_items), coverage(engine.support_items)
    donors = {
        (e["sample"], e["node"]): np.asarray(e["shape"])
        for e in engine.population_items + engine.support_items
        if "shape" in e
    }
    records = {r["sample"]: r for r in engine.records}

    @cache
    def raw_donor(sample_id, node_key):
        record = records[sample_id]
        tree = engine.structure(record["character"])
        node = next(n for n in tree["nodes"] if n.key == node_key)
        curves = record["image_curves"]
        return sample([np.asarray(curves[j]) for j in node.indexes])

    glyphs, parts = [], []
    for fold, rows in queries.items():
        own_authors = sorted(
            {r["writer"] for r in rows} & set(by_writer(engine.support))
        )
        for index, row in enumerate(rows, 1):
            char, writer = row["character"], row["writer"]
            owner = writer if writer in own_authors else None
            rival = (
                next((w for w in own_authors if w != writer), None) if owner else None
            )
            tree = engine.structure(char)
            known = [
                bool(population_count(groups[0], layout.key(n), char))
                for n in tree["nodes"]
                if n.kind == "component" and n.element
            ]
            meta = {
                "sample": row["sample"],
                "writer": writer,
                "rival": rival,
                "character": char,
                "page": row["source_page"],
                "fold": fold,
                "character_status": "seen"
                if char in engine.trained_characters
                else "unseen",
                "component_status": ("all_known" if all(known) else "has_unknown")
                if known
                else "no_named_parts",
                "confidence": row["confidence"],
            }
            target = describe([np.asarray(row["ink_skeleton"])], skeleton=True)
            references = sample(paths_of(row))
            initial = sample(paths_of(row, "curves"))
            estimate = describe(references)
            aligned_references = unify(references)
            actual = shape_boxes(tree["nodes"], aligned_references)
            candidates = {
                "reference": (sample(paths_of(row, "reference")), {}),
                "estimated": (initial, {}),
                "refit": (references, {}),
            }
            for stage in (*candidates, *TRIALS):
                cur, note = (
                    candidates[stage]
                    if stage in candidates
                    else traced_paths(engine, char, stage, owner, donors, raw_donor)
                )
                other, other_note = (
                    traced_paths(engine, char, stage, rival, donors, raw_donor)
                    if rival and stage in TRIALS
                    else (None, {})
                )
                feature = describe(cur)
                normalized = unify(cur)
                diagnostic = errors(feature, estimate)
                glyphs.append(
                    {
                        **meta,
                        "stage": stage,
                        **values(feature, "value_"),
                        **values(target, "target_"),
                        **compare(
                            feature,
                            target,
                            describe(other) if other is not None else None,
                        ),
                        "estimated_turn_error": diagnostic["turn_error"],
                        "estimated_angle_error": diagnostic["angle_error"],
                        "estimated_stroke_gap_error": diagnostic["stroke_gap_error"],
                        **structure_delta(aligned_references, normalized),
                        **relative_error(
                            tree, actual, shape_boxes(tree["nodes"], normalized)
                        ),
                        "retained_fraction": note.get("retained_fraction")
                        if stage
                        not in {"pre_repair", "single_example_pre", "isotropic_pre"}
                        else None,
                        "missing_strokes": max(0, len(references) - len(cur))
                        if stage in TRIALS
                        else None,
                    }
                )
                parts.extend(
                    component_rows(
                        engine,
                        meta,
                        stage,
                        row,
                        ((cur, note), (other, other_note)),
                        references,
                        groups,
                        rival,
                    )
                )
            if index % 25 == 0:
                print(f"{fold}: {index}/{len(rows)}", flush=True)
    glyph_transitions = paired_transitions(
        glyphs,
        ("sample",),
        [
            ("reference", "estimated"),
            ("estimated", "refit"),
            ("legacy_parts", "writer_shape"),
            ("relative_layout", "unanchored_parts"),
            ("unanchored_parts", "pre_repair"),
            ("pre_repair", "repaired"),
            ("hierarchical", "repaired"),
            ("pre_repair", "single_example_pre"),
            ("repaired", "single_example"),
            ("pre_repair", "isotropic_pre"),
            ("repaired", "isotropic"),
        ],
    )
    part_transitions = paired_transitions(
        parts,
        ("sample", "node"),
        [
            ("native_donor", "normalized_donor"),
            ("normalized_donor", "aggregated"),
            ("aggregated", "placed_points"),
            ("placed_points", "pre_repair"),
            ("pre_repair", "repaired"),
        ],
    )
    observations, repeats = observation_data(engine)
    lines, paragraph_examples = paragraphs(engine, queries["test"])
    cases = []
    glyph_stats = {(r["sample"], r["stage"]): r for r in glyphs}
    worst = sorted(
        queries["test"],
        key=lambda r: (
            glyph_stats[r["sample"], "repaired"]["own_chamfer"]
            - glyph_stats[r["sample"], "hierarchical"]["own_chamfer"]
        ),
    )
    gallery_ids = {r["sample"] for r in (worst[0], worst[-1])}
    failures = [
        {
            **glyph_stats[r["sample"], "repaired"],
            "baseline_distance": glyph_stats[r["sample"], "hierarchical"][
                "own_chamfer"
            ],
        }
        for r in worst[-10:][::-1]
    ]
    part_stats = defaultdict(list)
    for p in parts:
        part_stats[p["sample"]].append(p)
    for row in (r for fold in queries.values() for r in fold):
        case = case_data(engine, row, glyph_stats, part_stats[row["sample"]], donors)
        cases.append(case)

    tables = {
        "glyphs": glyphs,
        "components": parts,
        "stages": summarize(glyphs, ("fold", "stage")),
        "writer-stages": summarize(glyphs, ("fold", "writer", "stage")),
        "character-stages": summarize(glyphs, ("fold", "character", "stage")),
        "component-stages": summarize(parts, ("fold", "component", "stage")),
        "glyph-transitions": summarize(glyph_transitions, ("fold", "from", "to")),
        "component-transitions": summarize(part_transitions, ("fold", "from", "to")),
        "writer-component-stages": summarize(
            parts, ("fold", "writer", "component", "stage")
        ),
        "cohorts": summarize(
            glyphs, ("fold", "character_status", "component_status", "stage")
        ),
        "component-cohorts": summarize(
            parts, ("fold", "character_status", "population_known", "stage")
        ),
        "support-observations": observations,
        "support-repeats": repeats,
        "paragraph-pairs": lines,
    }
    for file, data in tables.items():
        export_csv(study.out / f"{file}.csv", data)
    write_extraction_contrast(study, queries["test"])
    write_json(study.out / "writing-prompts.json", prompts(engine))
    write_json(study.out / "failures.json", failures)
    gallery(
        study,
        [c for c in cases if c["sample"] in gallery_ids],
        paragraph_examples,
        [c for c in cases if c["fold"] == "test"],
    )
    # Expensive budget trials run after the primary diagnostic tables are saved.
    budgets = budget_trials(engine, queries["test"], study.spec)
    budget_summary = summarize(budgets, ("schedule", "budget", "stage"))
    export_csv(study.out / "budgets.csv", budgets)
    export_csv(study.out / "budget-summary.csv", budget_summary)
    budget_plot(study, budget_summary)
    export_csv(
        study.out / "writer-budgets.csv",
        summarize(budgets, ("writer", "schedule", "budget", "stage")),
    )
    manifest = {
        "schema": 1,
        "canonical": study.spec["canonical"],
        "seed": study.spec["seed"],
        "query_sha256": digest(source),
        "reference_sha256": study.catalog.model_hash,
        "phase29_checkpoint_sha256": engine.sha,
        "config_sha256": digest(study.path),
        "phase29_selection_sha256": digest(study.previous / "selection.json"),
        "phase29_split_sha256": digest(study.previous / "split.json"),
        "corpus": "JaWildText / Apache-2.0; mixed historical training bundle includes IngCrowd / CC BY-NC 4.0",
        "counts": {fold: len(rows) for fold, rows in queries.items()},
        "phase29_historical": historical_subset(study, queries["test"]),
        "glyph_transitions": tables["glyph-transitions"],
        "component_transitions": tables["component-transitions"],
        "stages": tables["stages"],
        "budget_summary": budget_summary,
        "paragraph_examples": paragraph_examples,
        "gallery": [c["sample"] for c in cases if c["sample"] in gallery_ids],
        "readability": None,
        "naturalness": None,
    }
    write_json(study.out / "report.json", manifest)
    # Publish the GUI bundle last. Individual cases use generated numeric IDs.
    for i, case in enumerate(cases):
        case["id"] = i
        write_json(study.out / "cases" / f"{i}.json", case)
    write_json(
        study.out / "index.json",
        {
            **{
                k: manifest[k]
                for k in (
                    "schema",
                    "canonical",
                    "corpus",
                    "counts",
                    "budget_summary",
                    "paragraph_examples",
                )
            },
            "cases": [
                {
                    k: c[k]
                    for k in (
                        "id",
                        "sample",
                        "writer",
                        "character",
                        "fold",
                        "character_status",
                        "elements",
                    )
                }
                for c in cases
            ],
        },
    )
