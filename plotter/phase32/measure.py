"""Score unknown text separately from transcript-assisted alignment and human review."""

from collections import Counter
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..phase24.ocr import normalize
from ..phase31.ocr_audit import align, iou

UNKNOWN = "ABCDE"


def associate(reference, detection):
    if not reference or not detection:
        return {}
    scores = np.array([[iou(r["box"], d["box"]) for d in detection] for r in reference])
    return {
        int(a): int(b)
        for a, b in zip(*linear_sum_assignment(scores, maximize=True), strict=True)
        if scores[a, b] >= 0.20
    }


def top_hit(token, char, k):
    if not token:
        return False
    scores = [a for a in token["alternatives"] if a["line"] > 0]
    ranked = sorted(scores, key=lambda a: (-a["line"], a["char"]))
    return char in {a["char"] for a in ranked[:k]}


def ground_metrics(token, reference, mask, *, cutoff):
    if (
        not reference
        or not reference.get("confirmed")
        or not token
        or not token.get("box")
    ):
        return {
            "region_iou": None,
            "ink_spill": None,
            "ink_missing": None,
            "neighbor_flag": None,
            "missing_flag": None,
            "teacher_error": None,
        }
    main = reference["box"]
    box = token["box"]
    x, y, r, b = box
    X, Y, R, B = main
    subset = mask[y:b, x:r].sum()
    truth = mask[Y:B, X:R].sum()
    area = (
        mask[max(y, Y) : min(b, B), max(x, X) : min(r, R)].sum()
        if max(y, Y) < min(b, B) and max(x, X) < min(r, R)
        else 0
    )
    overlap = iou(box, main)
    spill = float((subset - area) / max(1, subset))
    missing = float((truth - area) / max(1, truth))
    return {
        "region_iou": overlap,
        "ink_spill": spill,
        "ink_missing": missing,
        "neighbor_flag": int(spill > 0.05),
        "missing_flag": int(missing > 0.05),
        "teacher_error": int(
            token["char"] != reference["character"]
            or overlap < 0.80
            or spill > 0.05
            or missing > 0.05
        )
        if eligible(token, cutoff)
        else None,
    }


def eligible(token, cutoff):
    return bool(token and token.get("box") and token["quality"] >= cutoff)


def diagnostic(expected, token):
    if not token:
        return "deletion"
    before = token["base"]
    after = token["char"]
    if before == after:
        return "unchanged"
    if after == expected:
        return "fixed"
    return "harmed" if before == expected else "still_wrong"


def row_metrics(expected, token, kind, proxy_box, reference, mask, cutoff):
    has_box = token and token.get("box")
    adopted = eligible(token, cutoff)
    known = reference and reference.get("confirmed")
    return {
        "expected": expected,
        "predicted": token["char"] if token else None,
        "kind": kind,
        "edit_errors": int(kind != "match"),
        "transcript_count": int(expected is not None),
        "prediction_count": int(token is not None),
        "line_top3": int(top_hit(token, expected, 3)) if expected is not None else None,
        "line_top5": int(top_hit(token, expected, 5)) if expected is not None else None,
        "has_line_evidence": bool(
            token and any(x["line"] > 0 for x in token["alternatives"])
        ),
        "box_proxy_iou": iou(token["box"], proxy_box)
        if has_box and proxy_box
        else None,
        "known_box": bool(known),
        "adopted": int(adopted),
        "adopted_label_error": int(kind != "match") if adopted else None,
        "label_review_error": int(not token or token["char"] != reference["character"])
        if known
        else None,
        "human_missing_region": int(not has_box) if known else None,
        "correction": diagnostic(expected, token),
        **ground_metrics(token, reference, mask, cutoff=cutoff),
    }


def summarize(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    results = []
    counts = ["edit_errors", "transcript_count", "prediction_count", "adopted"]
    metrics = [
        "line_top3",
        "line_top5",
        "box_proxy_iou",
        "region_iou",
        "ink_spill",
        "ink_missing",
        "neighbor_flag",
        "missing_flag",
        "adopted_label_error",
        "teacher_error",
        "label_review_error",
        "human_missing_region",
    ]
    for group, items in sorted(groups.items()):
        fixed = Counter(x["correction"] for x in items)
        totals = {k: sum(x[k] for x in items) for k in counts}
        result = {
            **dict(zip(keys, group, strict=True)),
            **totals,
            "cer": totals["edit_errors"] / max(1, totals["transcript_count"]),
            "adoption_rate": totals["adopted"] / max(1, totals["prediction_count"]),
            "changes": fixed["fixed"] + fixed["harmed"] + fixed["still_wrong"],
            "fixed": fixed["fixed"],
            "harmed": fixed["harmed"],
            "still_wrong": fixed["still_wrong"],
            "human_reviewed": sum(x["known_box"] for x in items),
        }
        n = result["changes"]
        result["context_success_rate"] = fixed["fixed"] / n if n else None
        result["context_false_rate"] = (
            (fixed["harmed"] + fixed["still_wrong"]) / n if n else None
        )
        for k in metrics:
            data = [r[k] for r in items if r[k] is not None]
            result[k] = float(mean(data)) if data else None
            result[k + "_n"] = len(data)
        results.append(result)
    return results


def cutoff_trials(validation, thresholds):
    results = []
    for cutoff in thresholds:
        found = [r for r in validation if eligible(r["token"], cutoff)]
        errors = sum(r["expected"] != r["token"]["char"] for r in found)
        results.append(
            {
                "threshold": cutoff,
                "n": len(found),
                "errors": errors,
                "label_precision": 1 - errors / len(found) if found else None,
            }
        )
    # Maximize eligibility subject to validation label precision; keep the strictest option if none qualify.
    valid = [
        r
        for r in results
        if r["label_precision"] is not None and r["label_precision"] >= 0.97
    ]
    pick = (
        max(valid, key=lambda r: (r["n"], r["label_precision"], r["threshold"]))
        if valid
        else results[-1]
    )
    return pick["threshold"], results


def iter_scored(page, reference, predictions, matches):
    """Benchmark hooks never supply text to the decoder."""
    per_line = {}
    for j, r in enumerate(page.analysis["regions"]):
        per_line.setdefault(r["line"], []).append((j, r))
    for i, truth in enumerate(reference):
        expected = normalize(truth["text"])
        regions = per_line.get(i, [])
        if "".join(r["character"] for _, r in regions) != expected:
            regions = []
        j = matches.get(i)
        tokens = predictions[j] if j is not None else []
        for a, b, kind in align(expected, "".join(t["char"] for t in tokens)):
            identifier = (
                f"{page.id}-{i}-{a}" if a is not None else f"{page.id}-i-{j}-{b}"
            )
            rid, region = regions[a] if a is not None and regions else (None, None)
            yield {
                "id": identifier,
                "page": page.id,
                "writer": page.source["writer"],
                "line": i,
                "offset": a,
                "ocr_line": j,
                "ocr_slot": b,
                "expected": expected[a] if a is not None else None,
                "legacy_sample": f"jawild/{page.id}/{rid}" if rid is not None else None,
                "proxy_box": region["box"] if region else None,
                "token": tokens[b] if b is not None else None,
                "kind": kind,
            }
    for j, tokens in enumerate(predictions):
        if j in matches.values():
            continue
        for b, token in enumerate(tokens):
            yield {
                "id": f"{page.id}-i-{j}-{b}",
                "page": page.id,
                "writer": page.source["writer"],
                "line": None,
                "offset": None,
                "ocr_line": j,
                "ocr_slot": b,
                "expected": None,
                "legacy_sample": None,
                "proxy_box": None,
                "token": token,
                "kind": "insertion",
            }
