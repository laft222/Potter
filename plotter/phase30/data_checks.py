"""Measure real repeat variation and the visibility of writer differences after tracing."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from ..phase28.model import paths_of
from ..stroke_evaluate import export_csv
from .metrics import describe, errors, sample


def extraction_contrast(queries):
    by_character = defaultdict(list)
    features = {}
    for row in queries:
        by_character[row["character"]].append(row)
    result = []
    for character, rows in sorted(by_character.items()):
        # Restrict both strata to characters that occur in multiple writers' query pages.
        if len({r["writer"] for r in rows}) < 2:
            continue
        for row in rows:
            features[row["sample"]] = {
                "ink": describe([np.asarray(row["ink_skeleton"])], skeleton=True),
                "estimated": describe(sample(paths_of(row, "curves"))),
                "refit": describe(sample(paths_of(row))),
            }
        for a, b in combinations(rows, 2):
            for stage, feat in features[a["sample"]].items():
                distances = errors(feat, features[b["sample"]][stage])
                result.append(
                    {
                        "character": character,
                        "first": a["sample"],
                        "second": b["sample"],
                        "writer": a["writer"],
                        "writer_b": b["writer"],
                        "same_writer": a["writer"] == b["writer"],
                        "same_page": a["source_page"] == b["source_page"],
                        "stage": stage,
                        **distances,
                    }
                )
    return result


def write_extraction_contrast(study, queries):
    export_csv(study.out / "extraction-contrast.csv", extraction_contrast(queries))
