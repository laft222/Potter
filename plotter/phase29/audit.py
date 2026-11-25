"""Audit the Jōyō repertoire and choose useful writing prompts."""

from collections import Counter
from itertools import islice

import numpy as np

from ..data import read_json, write_json
from ..geometry import arc_samples
from ..phase28.evaluate import structure_delta
from ..phase28.model import complexity
from ..stroke_evaluate import export_csv
from .layout import context, key


def chunks(items, size):
    it = iter(items)
    while group := list(islice(it, size)):
        yield group


def select_prompts(engine, vocabulary, population, repeated):
    # Weight frequently used components and rare roles, but learn frequencies from fit only.
    counts = Counter(label for features in vocabulary.values() for label in features)
    weight = {
        label: (1 + np.log1p(frequency))
        / (1 + population[label] + repeated[label]) ** 0.5
        for label, frequency in counts.items()
    }
    picked = []
    remaining = set(weight)
    for _ in range(40):
        best = max(
            sorted(vocabulary),
            key=lambda c: (
                sum(weight[l] for l in vocabulary[c] & remaining)
                / (1 + 0.03 * len(engine.gen.glyphs[c].strokes))
            ),
        )
        fresh = vocabulary[best] & remaining
        if not fresh:
            break
        remaining -= fresh
        picked.append(
            {
                "character": best,
                "added_component_roles": sorted(fresh),
                "strokes": len(engine.gen.glyphs[best].strokes),
            }
        )
    return {
        "glyphs": picked,
        "writing_lines": [
            "".join(r["character"] for r in batch) for batch in chunks(picked, 10)
        ],
        "additional_role_coverage": len(weight) - len(remaining),
        "paper_note": "Writing prompts, not collected samples",
    }


def audit(study, engine):
    repertoire = engine.gen.plan.repertoire
    curves = {}
    rows = []
    known = Counter(
        e["label"] for e in engine.population_items if e["kind"] == "component"
    )
    roles_seen = Counter(
        e["context_key"] for e in engine.population_items if e["kind"] == "component"
    )
    before = read_json(study.out / "split.json")["phase28_fit_crops"]
    earlier_ids = {r["sample"] for r in engine.population[:before]}
    old_labels = {
        e["label"]
        for e in engine.population_items
        if e["kind"] == "component" and e["sample"] in earlier_ids
    }
    old_roles = {
        e["context_key"]
        for e in engine.population_items
        if e["kind"] == "component" and e["sample"] in earlier_ids
    }
    repeated = Counter(
        (e["context_key"], e["writer"], e["character"])
        for e in engine.population_items
        if e["kind"] == "component"
    )
    repeat_counts = Counter((label, writer) for label, writer, _ in repeated)
    repeat_roles = Counter(
        label for (label, _), count in repeat_counts.items() if count >= 2
    )
    totals = Counter()
    labels = set()
    for i, c in enumerate(repertoire, 1):
        t = engine.structure(c)
        _, roles, _ = context(t)
        parts = [
            (key(n), roles[j])
            for j, n in enumerate(t["nodes"])
            if n.kind == "component" and n.element
        ]
        labels.update(label for label, _ in parts)
        curves[c] = {label + "|" + role for label, role in parts}
        row = {
            "character": c,
            "strokes": len(t["samples"]),
            "complexity": complexity(len(t["samples"])),
            "structure": t["structure"],
            "components": len(parts),
            "observed_components": sum(label in known for label, _ in parts),
            "observed_roles": sum(label in roles_seen for label in curves[c]),
        }
        reference = t["samples"]
        for m in ("a", "e", "f"):
            result, note = engine.glyph(c, m)
            p = [arc_samples(s, 22) for s in result]
            geometry = structure_delta(reference, p)
            row.update({m + "_" + metric: int(val) for metric, val in geometry.items()})
            row[f"{m}_missing_strokes"] = len(reference) - len(result)
            row[f"{m}_fallback_strokes"] = note.get("fallback_strokes", 0)
            row[f"{m}_retention_after_repair"] = note.get("retained_fraction", 1.0)
        rows.append(row)
        if i % 200 == 0:
            print("Joyo", i, len(repertoire), flush=True)
    export_csv(study.out / "joyo-audit.csv", rows)
    for row in rows:
        totals.update(
            {
                k: v
                for k, v in row.items()
                if isinstance(v, int) and k[:2] in ("a_", "e_", "f_")
            }
        )
    universe = {label for v in curves.values() for label in v}
    write_json(
        study.out / "coverage.json",
        {
            "audited": len(rows),
            "component_labels": len(labels),
            "component_roles": len(universe),
            "seen_labels_before": len(labels & old_labels),
            "seen_labels_after": len(labels & known.keys()),
            "seen_roles_before": len(universe & old_roles),
            "seen_roles_after": len(universe & roles_seen.keys()),
            "repeat_writer_roles": len(universe & repeat_roles.keys()),
            "structure_totals": dict(totals),
            "f_full_fallback": sum(
                row["f_retention_after_repair"] == 0 for row in rows
            ),
        },
    )
    write_json(
        study.out / "writing-prompts.json",
        select_prompts(engine, curves, roles_seen, repeat_roles),
    )
