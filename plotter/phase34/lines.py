"""Measure line layout independently of glyph geometry."""

from collections import defaultdict
from itertools import pairwise

import numpy as np

from ..phase27.service import grid
from ..phase30.paragraph import runs
from ..phase31.metrics import sample


def glyph_boxes(paths):
    clouds = [np.concatenate(sample(glyph)) for glyph in paths]
    return np.asarray([[p.min(0), p.max(0)] for p in clouds])


def statistics(boxes, axis):
    if len(boxes) < 2:
        return None
    low, high = boxes[:, 0], boxes[:, 1]
    center = (low + high) / 2
    em = max(1.0, float(np.median(high[:, 1 - axis] - low[:, 1 - axis])))
    return {
        "gap": (low[1:, axis] - high[:-1, axis]) / em,
        "step": np.diff(center[:, axis]) / em,
        "cross": np.diff(center[:, 1 - axis]) / em,
    }


def writer_gaps(rows, directions):
    sources = defaultdict(list)
    for row in rows:
        sources[row["writer"], row["source_page"]].append(row)
    observed = defaultdict(list)
    for (writer, page), regions in sources.items():
        direction = directions[page]
        axis = int(direction == "vertical")
        for line in runs(regions):
            data = statistics(np.asarray([r["ink_box"] for r in line]), axis)
            observed[writer, direction].extend(data["gap"].tolist())
    # Shrink small samples towards a positive minimum amount of inter-glyph white space.
    return {
        k: float(np.clip(np.median([*values, 0.11, 0.11, 0.11]), 0.025, 0.70))
        for k, values in observed.items()
    }


def place(paths, text, direction, variant, gap):
    regular = grid(paths, [(c, 0, i) for i, c in enumerate(text)], direction)
    if variant == "grid" or len(paths) < 2:
        return regular
    axis = int(direction == "vertical")
    boxes = glyph_boxes(regular)
    em = max(1.0, float(np.median(np.diff(boxes, axis=1)[:, 0, 1 - axis])))
    offset = np.zeros(2)
    out = [regular[0]]
    for glyph, (a, b) in zip(regular[1:], pairwise(boxes), strict=True):
        offset[axis] += gap * em - (b[0, axis] - a[1, axis])
        out.append([p + offset for p in glyph])
    return out


def line_errors(paths, rows):
    axis = int(rows[0]["direction"] == "vertical")
    actual = statistics(glyph_boxes(paths), axis)
    truth = statistics(np.asarray([r["ink_box"] for r in rows]), axis)
    return {f"{k}_mae": float(np.abs(v - truth[k]).mean()) for k, v in actual.items()}
