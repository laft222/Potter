"""Check whether rendering real font silhouettes changes SDT's conclusions."""

import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from ..data import digest, read_json, write_json
from ..stroke_metrics import mean_metrics
from .data import WRITERS, StudyData
from .geometry import decode, score
from .sdt import SDT, condition_image, neutral_image

FONT_FILES = {
    "klee": "data/phase1.3/KleeOne-Regular.ttf",
    "tegomin": "data/phase1.2/NewTegomin-Regular.ttf",
    "tekitou": "data/phase1.2/TekitouPoem.ttf",
}


def compare_input(settings, output, source, weights, seed, font, threads):
    output = Path(output)
    study = StudyData(settings, seed, include_targets=True)
    cached = read_json(output / "sdt-raw.json")
    runner = SDT(source, weights, threads)
    query = "感謝おしカ"
    rows = []
    for writer in WRITERS:
        examples = study.figures(writer, 50)
        file = study.settings.parent / FONT_FILES[writer]
        original = cached["runs"][f"{writer}-50"]
        if [c for c, _ in examples] != original["support"]:
            raise ValueError("Input ablation requires the same support characters")
        start = perf_counter()
        glyphs = runner.generate(
            [neutral_image(c, file) for c, _ in examples], query, font
        )
        latency = (perf_counter() - start) / len(query)
        for c, tokens in zip(query, glyphs, strict=True):
            reference = [s.cubics for s in study.glyphs[c].strokes]
            target = study.curves(c, study.writers[writer]["target"][c])
            outlines, info = decode(tokens, reference)
            centerline, _ = decode(original["glyphs"][c]["tokens"], reference)
            rows.append(
                {
                    "writer": writer,
                    "character": c,
                    "font_sha256": digest(file),
                    "font_image": score(outlines, target),
                    "centerline_image": score(centerline, target),
                    "font_image_raw_tokens": tokens,
                    "font_image_eos": info["eos"],
                    "seconds_per_glyph": latency,
                }
            )
    few = [condition_image(study.curves(c, r)) for c, r in study.figures("klee", 12)]
    (prefix,) = runner.generate(few, "感", font)
    official = runner.upstream_cpu(few, "感", font)[0, : len(prefix)]
    max_delta = float(np.max(np.abs(official - prefix)))
    if max_delta > 1e-5:
        raise ValueError("Causal prefix differs from the upstream inference output")
    write_json(
        output / "input-ablation.json",
        {
            "condition": "Same 50 characters, normalized 64px font outlines versus centerline raster; 15 estimates.",
            "summary": {
                k: mean_metrics([r[k] for r in rows])
                for k in ("font_image", "centerline_image")
            },
            "upstream_equivalence": {
                "character": "感",
                "tokens": len(prefix),
                "maximum_absolute_token_delta": max_delta,
            },
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "rows": rows,
        },
    )
