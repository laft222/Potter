"""Secondary transfer checks with held-out lines and mismatched writer profiles."""

import numpy as np

from ..data import read_json, write_json
from ..geometry import CELL, arc_samples
from ..phase23.geometry import normalized, score
from ..stroke_evaluate import export_csv
from ..stroke_metrics import mean_metrics
from .model import ink_distance


def balance(curves, reference, part):
    a = [arc_samples(c, 24) for c in normalized(curves)]
    b = [arc_samples(c, 24) for c in normalized(reference)]
    centers = []
    for _, _, indices in part:
        u, v = (
            np.mean(np.concatenate([x[m] for m in indices]), axis=0) for x in (a, b)
        )
        centers.append(float(np.linalg.norm(u - v)))
    bins = [
        np.histogram2d(*np.concatenate(x).T, bins=4, range=((0, CELL), (0, CELL)))[0]
        for x in (a, b)
    ]
    x, y = [p / max(p.sum(), 1) for p in bins]
    return {
        "component_center_distance": float(np.mean(centers)) if len(part) > 1 else None,
        "cell_occupancy_tv": float(0.5 * np.abs(x - y).sum()),
    }


def secondary(study, ui, pages):
    held = set(study.setup["heldout"])
    budget = max(study.setup["budgets"])
    profiles = {
        n: read_json(study.output / "profiles" / f"handwriting_{n:03d}-{budget}.json")
        for n in study.setup["evaluation"]
    }
    writer_rows, line_rows = [], []
    for n in study.setup["evaluation"]:
        meta, rows, _ = pages[n]
        known = [r for r in rows if r["state"] == "accepted"]
        for r in known:
            c = r["character"]
            if c not in held:
                continue
            base = ui.gen.canonical(c)[0]
            for m, p in profiles.items():
                value, _ = ui.model.transform(p, c, base, "geometry", 1.0, 0.0)
                writer_rows.append(
                    {
                        "writer": n,
                        "profile_writer": m,
                        "same_writer": n == m,
                        "character": c,
                        **score(value, [np.asarray(k) for k in r["curves"]]),
                    }
                )
        if len(meta["lines"]) <= 1:
            continue
        train = [r for r in known if r["line"] == 0]
        if len(train) < 3:
            continue
        p = ui.model.train(train, [meta], meta["source"], study.setup["seed"])
        chars = set(p["trained_characters"])
        for r in known:
            c = r["character"]
            if r["line"] == 0 or c in chars:
                continue
            ref = [np.asarray(k) for k in r["curves"]]
            base = ui.gen.canonical(c)[0]
            learned, _ = ui.model.transform(p, c, base, "geometry", 1.0, 0.0)
            for method, path in (("classic", base), ("geometry", learned)):
                line_rows.append(
                    {
                        "writer": n,
                        "character": c,
                        "method": method,
                        "training_line": 0,
                        "heldout_line": r["line"],
                        "ink_chamfer": ink_distance(path, r),
                        **score(path, ref),
                    }
                )
    export_csv(study.output / "writer-identity.csv", writer_rows)
    export_csv(study.output / "line-holdout.csv", line_rows)
    measures = ("glyph_chamfer", "ink_chamfer", "matched_frechet")
    write_json(
        study.output / "secondary.json",
        {
            "writer_identity": [
                {
                    "same_writer": m,
                    "n": len(chosen),
                    **mean_metrics([{k: r.get(k) for k in measures} for r in chosen]),
                }
                for m in (True, False)
                if (chosen := [r for r in writer_rows if r["same_writer"] == m])
            ],
            "unseen_lines": [
                {
                    "method": m,
                    "n": len(chosen),
                    **mean_metrics([{k: r.get(k) for k in measures} for r in chosen]),
                }
                for m in ("classic", "geometry")
                if (chosen := [r for r in line_rows if r["method"] == m])
            ],
            "heldout_kanji_rule": "Training uses only line one. Evaluation uses later lines with any first-line characters excluded.",
        },
    )
