"""The Phase 3.1 estimator is held fixed; only hypothesis labels and boxes vary."""

import numpy as np
from skimage.morphology import skeletonize

from ..phase31.extract import legacy
from ..phase31.metrics import Target, apply, sample


def targets(page, box):
    x, y, r, b = box
    gray, raw = page.aligned_original(box)
    clean = page.clean[y:b, x:r]
    return Target(raw, clean, skeletonize(clean), gray)


def predict(page, reference, token):
    if not token or not token.get("box") or not reference.has(token["char"]):
        return None
    try:
        _, _, _, matrix, _, _, curves, _, _ = legacy(
            page, token["box"], reference.read(token["char"]), trace=False
        )
    except (ValueError, np.linalg.LinAlgError):
        return None
    return [apply(p, matrix) for p in curves]


def compare_teacher(page, reference, case, methods):
    box = case.get("teacher_box") or case["proxy_box"]
    if not box:
        return {}
    # Fixed observed crop, shared across methods. It is a legacy ROI proxy.
    target = targets(page, box)
    base = np.asarray(box[:2])
    cache = {}
    result = {}
    for code, token in methods.items():
        if not token or not token.get("box"):
            continue
        key = (token["char"], tuple(token["box"]))
        if key not in cache:
            curves = predict(page, reference, token)
            cache[key] = sample(curves) if curves else []
        polylines = cache[key]
        metrics = target.score([p - base for p in polylines])
        result[code] = {
            "scores": {
                k: v
                for k, v in metrics.items()
                if k
                in {
                    "ink_iou",
                    "ink_missing",
                    "ink_extra",
                    "outside_raw",
                    "skeleton_chamfer_100",
                    "points",
                }
            },
            "lines": [p.round(3).tolist() for p in polylines],
            "stroke_count": len(polylines),
        }
    return result
