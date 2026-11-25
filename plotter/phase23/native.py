"""Shared training and writer-adaptation runs for Plotter's displacement models."""

import resource
from pathlib import Path
from time import perf_counter

from ..data import digest, write_json
from ..phase2.data import read_pack, write_pack
from ..phase2.model import adapt, build_curves, predict, train, variation_modes
from .data import BASES, BUDGETS, WRITERS, StudyData

METHODS = ("stroke_rbf", "hierarchical", "gnn")


def baseline(settings, output, seed):
    dataset = StudyData(settings, seed)
    output = Path(output)
    manifest = {}
    for writer in WRITERS:
        group = dataset.writers[writer]
        base = BASES.get(writer)
        base_file = dataset.root / f"phase2.1/writers/{base}-base.json.gz"
        base_model = read_pack(base_file) if base else None
        for budget in BUDGETS:
            examples = dataset.figures(writer, budget)
            start = perf_counter()
            if base:
                checkpoint = base_model
                profiles = {
                    m: adapt(checkpoint, examples, dataset.store, m) for m in METHODS
                }
            else:
                checkpoint = train(examples, dataset.store, seed, methods=METHODS)
                profiles = {}
            seconds = perf_counter() - start
            variation = (
                variation_modes(checkpoint, examples, dataset.store, "hierarchical")
                if writer == "klee" and budget == 50
                else None
            )
            model = {
                **checkpoint,
                "source": dataset.source,
                "kind": "kanji-stroke-model",
                "writer": group["provenance"],
                "default": "hierarchical",
                "support": [c for c, _ in examples],
                "phase23_profiles": profiles,
                "phase23_base": base,
                "phase23_base_sha256": digest(base_file) if base else None,
                "phase23_teacher_hashes": group["paths"],
            }
            if variation is not None:
                model["variation"] = variation
            key = f"{writer}-{budget}"
            file = output / "models" / f"{key}.json.gz"
            write_pack(file, model)
            manifest[key] = {
                "support": model["support"],
                "base_writer": base,
                "fit_seconds_all_methods": seconds,
                "checkpoint_bytes": file.stat().st_size,
                "sha256": digest(file),
            }
    write_json(
        output / "training.json",
        {
            "runs": manifest,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "split_seed": seed,
        },
    )


def native_prediction(dataset, model, character, method):
    block = dataset.store(character)
    params = predict(model, block, method, model["phase23_profiles"].get(method))
    curves, _ = build_curves(dataset.glyphs[character], *params, "faithful")
    return curves, params
