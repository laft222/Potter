"""Fit detached kana marks against observed ink, independently of the base character."""

import numpy as np
from scipy.ndimage import find_objects, label
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from skimage.morphology import skeletonize

from ..geometry import CELL
from ..phase13.letter import curve_bounds
from ..phase24.estimate import RESOLUTION, normalized_ink
from ..raster import image_points
from .common import bounds, cloud, variant_of


def frames(curves, count):
    body = bounds(cloud(curves[:count]))
    height = max(np.ptp(body, axis=0)[1], 15.0)
    marks = [cloud([c], 28) for c in curves[count:]]
    return body, height, marks


def component_signature(points, anchor, height, *, ring=False):
    mean = points.mean(axis=0)
    offsets = (mean - anchor) / height
    if ring:
        span = np.ptp(points, axis=0) / height
        return np.r_[offsets, span, 0.0]
    _, _, axes = np.linalg.svd(points - mean, full_matrices=False)
    principal = axes[0]
    angle = np.arctan2(principal[1], principal[0]) % np.pi
    span = np.ptp((points - mean) @ principal) / height
    return np.r_[offsets, span, np.cos(2 * angle), np.sin(2 * angle)]


def annotated_parts(mask, record, original, reference):
    """Map hand-audited ink regions into the unchanged Phase 2.4 glyph frame."""
    start = np.array(original[:2])
    extent = np.array(original[2:]) - start
    rect = curve_bounds(reference)
    scale = min(88.0, np.ptp(rect, axis=0).max()) / max(extent)
    size = np.maximum(1, np.round(extent * scale / CELL * RESOLUTION).astype(int))
    center = np.clip(rect.mean(axis=0), 17, 92) / CELL * RESOLUTION
    dest = np.clip(np.round(center - size / 2), 1, RESOLUTION - size - 1)

    def get(box, centerline):
        x0, y0, x1, y1 = box
        patch = mask[y0:y1, x0:x1]
        pixels = np.argwhere(skeletonize(patch) if centerline else patch)[:, ::-1]
        return (
            ((pixels + 0.5 + [x0, y0] - start) * size / extent + dest)
            * CELL
            / RESOLUTION
        )

    return bounds(get(record["body"], False)), [get(b, True) for b in record["marks"]]


def image_mark(mask, row, generator, annotation=None):
    c = row["character"]
    split = variant_of(c, generator.glyphs) if c in generator.glyphs else None
    if not split or "curves" not in row:
        return None
    _, kind, count = split
    reference = [s.cubics for s in generator.glyphs[c].strokes]
    raster = normalized_ink(mask, row["box"], reference)
    labels, _ = label(raster, structure=np.ones((3, 3)))
    # Whole-character Phase 2.4 estimates can misassign a diacritic. Use only its body.
    body, height, _ = frames([np.asarray(k) for k in row["curves"]], count)
    ref_body, ref_height, ref_marks = frames(reference, count)
    expect = [
        (p.mean(axis=0) - ref_body[0]) / ref_height * height + body[0]
        for p in ref_marks
    ]
    pieces = []
    for i, region in enumerate(find_objects(labels), 1):
        if region is None:
            continue
        ys, xs = region
        if min(ys.stop - ys.start, xs.stop - xs.start) < 1:
            continue
        if max(ys.stop - ys.start, xs.stop - xs.start) > 39:
            continue
        piece = labels == i
        if piece.sum() < 4:
            continue
        pts = image_points(skeletonize(piece))
        if len(pts) < 3 or np.ptp(pts, axis=0).max() < 1.0:
            continue
        pieces.append(pts)
    if annotation:
        body, pieces = annotated_parts(mask, annotation, row["box"], reference)
        height = max(np.ptp(body, axis=0)[1], 15.0)
    if len(pieces) < len(expect):
        return {
            "character": c,
            "kind": kind,
            "status": "detached_components_unavailable",
        }
    costs = cdist(expect, [p.mean(0) for p in pieces])
    i, j = (
        (np.arange(len(expect)), np.arange(len(expect)))
        if annotation
        else linear_sum_assignment(costs)
    )
    ring = kind == "handakuten"
    limit = min(18.0, max(8.0, 0.34 * height))
    if not annotation and max(costs[i, j]) > limit:
        return {
            "character": c,
            "kind": kind,
            "status": "detached_components_far_from_anchor",
        }
    learned = [component_signature(pieces[k], body[0], height, ring=ring) for k in j]
    anchor = [
        component_signature(p, ref_body[0], ref_height, ring=ring) for p in ref_marks
    ]
    # An orientation is axial, so store a signed angle difference modulo 180°.
    delta = np.array(learned) - anchor
    if not ring:

        def angle(v):
            return np.arctan2(v[:, 4], v[:, 3]) / 2

        delta[:, 3] = (
            angle(np.array(learned)) - angle(np.array(anchor)) + np.pi / 2
        ) % np.pi - np.pi / 2
        delta[:, 4] = 0.0
    return {
        "character": c,
        "kind": kind,
        "status": "accepted",
        "delta": delta.tolist(),
        "centers": [pieces[k].mean(0).tolist() for k in j],
        "observed_signatures": np.array(learned).tolist(),
        "reviewed_annotation": annotation,
        "observed_body_bounds": body.tolist(),
        "anchor_distances": costs[i, j].tolist(),
        "boxes": [bounds(pieces[k]).tolist() for k in j],
    }


def learned_marks(records, *, exclude=()):
    result = {}
    for kind in ("dakuten", "handakuten"):
        support = [
            r
            for r in records
            if r["kind"] == kind
            and r["status"] == "accepted"
            and r["character"] not in exclude
        ]
        result[kind] = {
            "count": len(support),
            "writers": sorted({r["writer"] for r in support if "writer" in r}),
            "delta": np.median([r["delta"] for r in support], axis=0).tolist()
            if support
            else None,
        }
    return result


def apply_marks(curves, reference, split, delta, strength, guard=True):
    """Transfer relative mark placement and shape; keep the base strokes untouched."""
    _, kind, count = split
    body, height, _ = frames(curves, count)
    ref, ref_height, marks = frames(reference, count)
    scale = height / ref_height
    ring = kind == "handakuten"
    targets = []
    for i, p in enumerate(marks):
        mid = p.mean(0)
        offset = (mid - ref[0]) / ref_height
        baseline = reference[count + i]
        change = delta[i] if delta is not None else np.zeros(5)
        anchor = (
            body[0] + (offset + np.clip(change[:2], -0.24, 0.24) * strength) * height
        )
        if ring:
            extent = np.maximum(np.ptp(p, axis=0) / ref_height, 0.03)
            resize = np.clip(1 + change[2:4] / extent * strength, 0.6, 1.55)
            segment = (baseline - mid) * resize * scale + anchor
        else:
            length = max(component_signature(p, ref[0], ref_height)[2], 0.04)
            length_scale = np.clip(1 + change[2] / length * strength, 0.57, 1.48)
            radians = np.clip(change[3] * strength, -0.65, 0.65)
            rotation = np.array(
                [
                    [np.cos(radians), np.sin(radians)],
                    [-np.sin(radians), np.cos(radians)],
                ]
            )
            segment = (baseline - mid) @ rotation * scale * length_scale + anchor
        targets.append(segment)
    output = [*curves[:count], *targets]
    return separate_marks(output, split, curves[count:]) if guard else output


def separate_marks(curves, split, originals=()):
    """Enforce pen clearance after size and rhythm adjustments."""
    _, kind, count = split
    targets = curves[count:]
    current = cloud(curves[:count], 36)

    def clean(parts):
        if min(cdist(cloud([part], 36), current).min() for part in parts) < 3.5:
            return False
        return (
            kind != "dakuten"
            or cdist(cloud(parts[:1], 36), cloud(parts[1:], 36)).min() >= 3.0
        )

    if kind == "dakuten":
        first, second = targets
        gap = cdist(cloud([first], 36), cloud([second], 36)).min()
        if gap < 3.1:
            direction = cloud([second]).mean(0) - cloud([first]).mean(0)
            heading = direction / max(np.linalg.norm(direction), 0.1)
            targets = [first - (3.1 - gap) * heading, second + (3.1 - gap) * heading]
    candidates = [(targets, (0.0, 1.0, 2.0, 4.0, 7.0, 10.0, 14.0))]
    if len(originals):
        candidates.append((originals, (0.0, 2.0, 5.0, 9.0, 15.0)))
    for parts, moves in candidates:
        for move in moves:
            trial = [part + [move * 0.75, -move * 0.65] for part in parts]
            if clean(trial):
                return [*curves[:count], *trial]
    return curves
