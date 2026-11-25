"""Match detected lines and symbols to the public transcript with explicit omissions."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..phase24.ocr import lines, normalize, segment


def iou(a, b):
    a, b = np.array(a), np.array(b)
    intersection = np.maximum(
        0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    ).prod()
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection
    return float(intersection / union) if union else 0.0


def align(expected, detected):
    """Levenshtein traceback retaining substitutions and unmatched symbol indexes."""
    costs = np.zeros((len(expected) + 1, len(detected) + 1), dtype=int)
    costs[:, 0] = range(len(expected) + 1)
    costs[0] = range(len(detected) + 1)
    for i, a in enumerate(expected, 1):
        for j, b in enumerate(detected, 1):
            costs[i, j] = min(
                costs[i - 1, j] + 1, costs[i, j - 1] + 1, costs[i - 1, j - 1] + (a != b)
            )
    steps = []
    i, j = len(expected), len(detected)
    while i or j:
        if (
            i
            and j
            and costs[i, j]
            == costs[i - 1, j - 1] + (expected[i - 1] != detected[j - 1])
        ):
            i, j = i - 1, j - 1
            steps.append(
                (i, j, "match" if expected[i] == detected[j] else "substitution")
            )
        elif i and costs[i, j] == costs[i - 1, j] + 1:
            i -= 1
            steps.append((i, None, "deletion"))
        else:
            j -= 1
            steps.append((None, j, "insertion"))
    return list(reversed(steps))


def compare(analysis, raw, mask):
    if raw is None:
        return {"state": "unavailable", "lines": [], "regions": [], "alignment": []}
    vertical, detected = lines(raw, mask.shape[::-1])
    expected = analysis["lines"]
    alignments, ocr_regions = [], {}
    for i, line in enumerate(detected):
        ocr_regions[i] = segment(mask, line["box"], line["text"], vertical)
    scores = np.array([[iou(a["box"], b["box"]) for b in detected] for a in expected])
    assigned = (
        {
            int(i): int(j)
            for i, j in zip(*linear_sum_assignment(scores, maximize=True), strict=True)
            if scores[i, j] >= 0.20
        }
        if len(detected) and len(expected)
        else {}
    )
    published = {
        i: [(index, r) for index, r in enumerate(analysis["regions"]) if r["line"] == i]
        for i in range(len(expected))
    }
    for i, line in enumerate(expected):
        j = assigned.get(i)
        text = detected[j]["text"] if j is not None else ""
        # The transcript can exist even if segmentation failed. Keep those deletions in CER.
        regions = published[i]
        for a, b, kind in align(normalize(line["text"]), text):
            sid, region = (
                regions[a]
                if a is not None and len(regions) == len(line["text"])
                else (None, None)
            )
            ocr = (
                ocr_regions[j][b]
                if b is not None and len(ocr_regions[j]) == len(text)
                else None
            )
            alignments.append(
                {
                    "line": i,
                    "ocr_line": j,
                    "region": sid,
                    "kind": kind,
                    "expected": line["text"][a] if a is not None else None,
                    "detected": text[b] if b is not None else None,
                    "ocr_box": ocr["box"] if ocr else None,
                    "box_iou": iou(ocr["box"], region["box"])
                    if ocr and region
                    else None,
                    "line_iou": float(scores[i, j]) if j is not None else None,
                }
            )
    for j in sorted(set(ocr_regions) - set(assigned.values())):
        text = detected[j]["text"]
        for k, char in enumerate(text):
            alignments.append(
                {
                    "line": None,
                    "ocr_line": j,
                    "region": None,
                    "kind": "insertion",
                    "expected": None,
                    "detected": char,
                    "ocr_box": ocr_regions[j][k]["box"]
                    if len(ocr_regions[j]) == len(text)
                    else None,
                    "box_iou": None,
                    "line_iou": None,
                }
            )
    return {
        "state": "measured",
        "orientation": "vertical" if vertical else "horizontal",
        "lines": detected,
        "regions": [
            {"line": j, **r} for j, items in ocr_regions.items() for r in items
        ],
        "alignment": alignments,
        "matched_lines": len(assigned),
    }
