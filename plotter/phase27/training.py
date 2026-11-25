"""Fit scan exemplars, a matched deformation control, and an independent layout model."""

from collections import defaultdict

import numpy as np
from PIL import Image

from ..data import digest, read_json, write_json
from ..phase24.model import StyleEngine
from ..phase24.ocr import ink
from .corpus import frame, landmarks, pages
from .layout import fit_layout, observations
from .shape import family, ink_refit


def corpus_records(folder, rows, writer):
    with Image.open(folder / "working.png") as source:
        mask = ink(source)
    records = []
    for row in rows:
        if not row["review_pass"]:
            continue
        a = landmarks(mask, row)
        if a is None:
            continue
        paths = [np.asarray(x) for x in row["curves"]]
        target = np.asarray(row["ink_skeleton"])
        improved = ink_refit(paths, target)
        scale, offset = frame(row)
        records.append(
            {
                **row,
                "writer": writer,
                "page": 0,
                "image_curves": [p.tolist() for p in improved],
                "page_scale": scale.tolist(),
                "page_offset": offset.tolist(),
                "ink_box": a["ink_box"].tolist(),
                "density": a["density"],
                "ink_amount": a["ink_amount"],
                "page_ink_skeleton": a["points"].tolist(),
            }
        )
    return records


def make_profile(gen, records, meta, seed, label):
    return StyleEngine(gen).train(records, meta, {"writer_id": label}, seed)


def train(study):
    gen = study.studio.generator("klee")
    saved = {}
    report = []
    holdout = {family(c) for c in study.spec["held_chars"]}
    scopes = defaultdict(list)
    for writer, folder, meta, rows in pages(study):
        number = int(writer[-3:])
        role = (
            "test"
            if 29 <= number <= 36 or number in study.spec["test_writers"]
            else "fit"
        )
        records = corpus_records(folder, rows, writer)
        saved[writer] = {"role": role, "records": records}
        # Store a locator for source preview. The entry is never accepted from a user.
        report.append(
            {
                "writer": writer,
                "role": role,
                "regions": len(records),
                "source_image_sha256": meta["source"].get("image_sha256")
                or meta["source"].get("sha256"),
                "strokes_sha256": digest(folder / "strokes.json"),
            }
        )
        if role == "fit":
            scopes[role].extend(records)
    path = study.output / "teachers.json"
    write_json(path, saved)
    strict = [r for r in scopes["fit"] if family(r["character"]) not in holdout]
    if len(strict) < 25:
        raise ValueError(
            "Not enough reliable independent handwriting regions for Phase 2.7"
        )
    # Both deformation and stroke lookup see exactly the same records for each experiment.
    models = {}
    for protocol, records in (("strict", strict), ("seen", scopes["fit"])):
        model = make_profile(gen, records, [], study.spec["seed"], "paper_pool")
        models[protocol] = {
            "deformation": model,
            "support": [[r["writer"], r["index"]] for r in records],
        }
    layout = {}
    for protocol in ("strict", "seen"):
        corpus = []
        for writer, item in saved.items():
            if item["role"] == "fit":
                rows = [
                    r
                    for r in item["records"]
                    if protocol == "seen" or family(r["character"]) not in holdout
                ]
                obs = observations(rows, gen)
                if obs:
                    corpus.append(obs)
        layout[protocol] = fit_layout(corpus)
    write_json(
        study.output / "model.json",
        {
            "schema": 1,
            "seed": study.spec["seed"],
            "baseline_sha256": gen.model_hash,
            "teachers_sha256": digest(path),
            "fit_holdout_families": sorted(holdout),
            "models": models,
            "layout": layout,
            "pages": report,
            "scope": "CC BY-NC 4.0 research",
        },
    )
    root = study.output / "tablet"
    if (root / "manifest.json").is_file():
        for page in read_json(root / "manifest.json")["images"]:
            folder = root / page
            if (folder / "strokes.json").is_file():
                records = corpus_records(
                    folder, read_json(folder / "strokes.json"), "jawild_2"
                )
                write_json(folder / "teachers.json", records)
