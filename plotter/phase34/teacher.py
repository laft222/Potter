"""Attach conservative native image paths to the existing ordered teacher format."""

from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from skimage.morphology import skeletonize

from ..geometry import arc_samples
from ..phase12.curves import encode_pairs
from ..phase24 import ocr
from ..phase27.corpus import frame
from ..phase31.metrics import Target, affine, apply, sample
from ..phase33.reconstruct import curve, native_geometry, original_crop

OPTIONS = {"branch_radius_ratio": 0.85, "curve_error_px": 0.50}


def load_page(path):
    with Image.open(path) as image:
        original = image.convert("RGB")
    working, meta = ocr.prepare(path)
    matrix = np.asarray(meta["working_from_original"])
    return SimpleNamespace(
        original_rgb=original,
        raw_clean=ocr.ink(original),
        working=working,
        clean=ocr.ink(working),
        matrix=matrix,
        inverse=np.linalg.inv(matrix),
    )


def target_for(page, box):
    x, y, r, b = box
    mask = page.clean[y:b, x:r]
    # Compare both teachers to the same visible ink in the corrected crop.
    gray = np.asarray(page.working.crop(box).convert("L"))
    return Target(mask, mask, skeletonize(mask), gray)


def assign(teacher, candidates, radius):
    """Match each visible route at most once. References provide IDs and directions."""
    if not candidates:
        return {}
    truth = [arc_samples(p, 21) for p in teacher]
    routes = [arc_samples(p, 21) for p in candidates]
    floor = max(2.5, radius * 2.5)
    ref_length = [np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in truth]
    route_length = [np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in routes]
    cost = np.full((len(truth), len(routes) + len(truth)), 1.02)
    reverse = {}
    for i, p in enumerate(truth):
        for j, q in enumerate(routes):
            if not 0.57 <= route_length[j] / max(ref_length[i], 0.001) <= 1.64:
                continue
            errors = [np.linalg.norm(p - x, axis=1) for x in (q, q[::-1])]
            flip = bool(errors[1].mean() < errors[0].mean())
            diff = errors[flip]
            if diff[[0, -1]].max() <= max(floor * 1.9, ref_length[i] * 0.30):
                cost[i, j] = 0.73 * diff.mean() / floor + 0.27 * abs(
                    np.log(route_length[j] / ref_length[i])
                )
                reverse[i, j] = flip
    matches = {}
    for i, j in zip(*linear_sum_assignment(cost), strict=True):
        if j >= len(routes) or (i, j) not in reverse:
            continue
        runner_up = min(np.delete(cost[i], j))
        if cost[i, j] < 0.90 and runner_up - cost[i, j] >= 0.10:
            matches[int(i)] = (int(j), reverse[i, j], float(cost[i, j]))
    return matches


def encode(row, glyph, curves):
    global_, local = encode_pairs(glyph, curves)
    return {**row, "global": global_.tolist(), "local": local.tolist()}


def build(row, glyph, page, strategy):
    box = row["box"]
    target = target_for(page, box)
    scale, origin = frame(row)
    to_crop = affine(scale, np.asarray(origin) - box[:2])
    inverse = np.linalg.inv(to_crop)
    archive = [np.asarray(p) for p in row["image_curves"]]
    aligned = [apply(p, to_crop) for p in archive]
    baseline = target.score(sample(aligned))
    mask, native_frame, _ = original_crop(page, box)
    _, _, _, variants = native_geometry(
        mask, OPTIONS, None, np.linalg.inv(native_frame)
    )
    routes = variants[strategy][0]
    paths = [apply(curve(p, mask, 0.5)[0], native_frame) for p, _ in routes]
    matched = assign(aligned, paths, target.radius)
    curves = aligned.copy()
    substituted = []
    for i, (j, flipped, cost) in matched.items():
        p = paths[j][::-1, ::-1] if flipped else paths[j]
        old = target.score(sample([aligned[i]]), full=False)
        new = target.score(sample([p]), full=False)
        if new["outside_raw"] <= min(0.07, old["outside_raw"] + 0.015):
            curves[i] = p
            substituted.append(
                {
                    "stroke": i + 1,
                    "route": routes[j][1],
                    "cost": cost,
                    "direction": "inferred_from_reference",
                }
            )
    after = target.score(sample(curves))
    passed = bool(
        substituted
        and after["ink_iou"] >= baseline["ink_iou"] + 0.006
        and after["outside_raw"] <= baseline["outside_raw"] + 0.01
    )
    scores = ("ink_iou", "ink_missing", "outside_raw", "ink_extra")
    return {
        "sample": row["sample"],
        "writer": row["writer"],
        "character": row["character"],
        "strategy": strategy,
        "accepted": passed,
        "stroke_count": len(archive),
        "substituted": substituted,
        "native_route_count": len(routes),
        "before": {k: baseline[k] for k in scores},
        "after": {k: after[k] for k in scores},
        "from_cell": to_crop.tolist(),
        "archive": [p.tolist() for p in archive],
        "curves": [apply(p, inverse).tolist() for p in curves],
    }


def visible_affine(rows, glyphs):
    """Learn a writer's log aspect offsets from pixels, with script shrinkage."""
    from collections import defaultdict

    offsets = defaultdict(list)
    from ..phase24.model import family

    for row in rows:
        ink = np.asarray(row["page_ink_skeleton"])
        ref = np.concatenate(
            [arc_samples(s.cubics, 25) for s in glyphs[row["character"]].strokes]
        )
        spans = [np.maximum(np.ptp(x, axis=0), 1) for x in (ink, ref)]
        delta = np.log(spans[0][0] / spans[0][1]) - np.log(spans[1][0] / spans[1][1])
        offsets[family(row["character"])].append(float(delta))
    global_offset = float(np.median([v for group in offsets.values() for v in group]))
    return {
        k: float((len(v) * np.median(v) + 5 * global_offset) / (len(v) + 5))
        for k, v in offsets.items()
    } | {"all": global_offset}


def calibrate(paths, offset, strength, canonical):
    if not strength:
        return paths
    points = np.concatenate([arc_samples(p, 25) for p in paths])
    ref = np.concatenate([arc_samples(p, 25) for p in canonical])
    width, height = np.maximum(np.ptp(points, axis=0), 1)
    refw, refh = np.maximum(np.ptp(ref, axis=0), 1)
    drift = np.clip(np.log(refw / refh) + offset - np.log(width / height), -0.40, 0.40)
    center = (points.max(0) + points.min(0)) / 2
    scales = np.exp(np.array([0.5, -0.5]) * drift * strength)
    return [(p - center) * scales + center for p in paths]
