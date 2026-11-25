"""Cache native SDT tokens before any coordinate normalization or curve fitting."""

from pathlib import Path
from time import perf_counter

import numpy as np

from ..data import digest, read_json, write_json
from .data import BUDGETS, DEMOS, QUERY, WRITERS, StudyData
from .sdt import CHECKPOINT_SHA, COMMIT, FONT, SDT, condition_image


def infer(settings, output, source, weights, seed, *, batch=8, threads=2, font=FONT):
    dataset = StudyData(settings, seed)
    output = Path(output)
    raw_path = output / "sdt-raw.json"
    provenance = {
        "checkpoint_sha256": CHECKPOINT_SHA,
        "source_commit": COMMIT,
        "neutral_font_sha256": digest(Path(font)),
        "settings_sha256": digest(Path(settings)),
        "teacher_hashes": {w: v["paths"] for w, v in dataset.writers.items()},
        "torch": None,
        "seed": seed,
        "batch_size": batch,
        "threads": threads,
        "native_format": "SDT (dx, dy, pen_down, pen_up, eos); EOS has no position",
    }
    runner = SDT(source, weights, threads)
    provenance["torch"] = runner.torch.__version__
    if raw_path.is_file():
        saved = read_json(raw_path)
        if saved["provenance"] != provenance:
            raise ValueError(
                "Raw cache uses different conditions; choose a separate output directory"
            )
    else:
        saved = {
            "provenance": provenance,
            "model_load_seconds": runner.load_seconds,
            "runs": {},
        }
    jobs = saved["runs"]
    for writer in WRITERS:
        images = {
            c: condition_image(dataset.curves(c, target))
            for c, target in dataset.figures(writer, max(BUDGETS))
        }
        for budget in BUDGETS:
            support = dataset.writers[writer]["support"][:budget]
            chars = list(QUERY) + dataset.writers[writer]["seen"]
            if budget == 50:
                chars += list(DEMOS)
            key = f"{writer}-{budget}"
            if key in jobs:
                continue
            rows = {}
            for i in range(0, len(chars), batch):
                part = chars[i : i + batch]
                start = perf_counter()
                results = runner.generate([images[c] for c in support], part, font)
                elapsed = (perf_counter() - start) / len(part)
                rows.update(
                    {
                        c: {"tokens": r, "batch_seconds_per_glyph": elapsed}
                        for c, r in zip(part, results, strict=True)
                    }
                )
            jobs[key] = {"support": support, "glyphs": rows}
            write_json(raw_path, saved)
            print(f"SDT {key}: {len(rows)} glyphs", flush=True)
    if "klee-50-repeat" not in jobs:
        support = jobs["klee-50"]["support"]
        images = {
            c: condition_image(dataset.curves(c, target))
            for c, target in dataset.figures("klee", 50)
        }
        rng = np.random.default_rng(seed)
        versions = []
        for _ in range(8):
            selected = sorted(rng.choice(support, size=15, replace=False).tolist())
            (raw,) = runner.generate([images[c] for c in selected], "感", font)
            versions.append({"support": selected, "tokens": raw})
        jobs["klee-50-repeat"] = versions
        write_json(raw_path, saved)
    return raw_path
