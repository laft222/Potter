"""Absolute scan-derived exemplars and component synthesis for unseen text."""

import unicodedata
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from ..geometry import arc_samples
from ..phase12.curves import quality_signature, valid_variant
from ..phase23.geometry import polyline
from ..phase25.common import bounds, cloud
from ..stroke_metrics import chamfer


def family(c):
    return unicodedata.normalize("NFD", c)[0]


def centered(paths, size=80.0):
    box = bounds(cloud(paths, 32))
    return [
        (p - box.mean(0)) * size / max(float(np.ptp(box, axis=0).max()), 0.5) + 54.5
        for p in paths
    ]


def anchored(points):
    box = bounds(points)
    return (points - box.mean(0)) / max(np.ptp(box, axis=0).max(), 1.0)


def visible_frame(paths):
    return anchored(cloud(paths, 36)) * 80.0


def ink_refit(paths, skeleton, *, trace=None):
    """Re-estimate the image centerline with image evidence and stable branch identity."""
    before = [arc_samples(p, 36) for p in paths]
    distances = cdist(np.concatenate(before), skeleton)
    owner = distances.min(axis=0).reshape(1, -1)
    assigned = distances.reshape(len(before), 36, -1).min(axis=1)
    pieces = []
    adjusted = []
    for i, (p, current) in enumerate(zip(before, paths, strict=True)):
        # Ink shared by neighboring branches is downweighted rather than reassigned.
        allowed = assigned[i] <= owner[0] + 0.8
        if not allowed.any():
            pieces.append(current)
            if trace is not None:
                adjusted.append(p)
            continue
        points = skeleton[allowed]
        dist = cdist(p, points)
        closest = dist.argmin(axis=1)
        match = points[closest] - p
        valid = dist[np.arange(len(p)), closest] < 8.5
        weights = np.where(valid, 0.90, 0.0)
        d = gaussian_filter1d(match * weights[:, None], 1.6, axis=0, mode="nearest")
        fitted = polyline(p + d, smooth=True)
        pieces.append(fitted)
        if trace is not None:
            adjusted.append(p + d)
    base_cost = chamfer(cdist(cloud(paths, 48), skeleton))
    new_cost = chamfer(cdist(cloud(pieces, 48), skeleton))
    accepted = new_cost < base_cost * 0.99
    if trace is not None:
        trace.update({"knots": adjusted, "candidate": pieces, "accepted": accepted,
                      "before_skeleton_cost": base_cost, "candidate_skeleton_cost": new_cost})
    return pieces if accepted else paths


def descriptor(paths):
    p = np.concatenate([arc_samples(c, 12) for c in paths])
    extent = np.ptp(p, axis=0)
    span = max(float(extent.max()), 0.1)
    return (p - bounds(p).mean(0)) / span


def transfer(source, source_ref, target_ref):
    old = bounds(cloud(source_ref, 20))
    new = bounds(cloud(target_ref, 20))
    gain = max(float(np.ptp(new, axis=0).max()), 0.1) / max(
        float(np.ptp(old, axis=0).max()), 0.1
    )
    return [(p - old.mean(0)) * gain + new.mean(0) for p in source]


class Exemplars:
    def __init__(self, gen, records):
        self.gen = gen
        self.by_char = defaultdict(list)
        for row in records:
            if row["character"] not in gen.glyphs:
                continue
            self.by_char[row["character"]].append(row)
        self.parts = defaultdict(list)
        self.strokes = []
        self.assembled = {}
        for char, instances in self.by_char.items():
            row = self.medoid(instances)
            # These trajectories are in the registered reference cell but contain real residual ink.
            shape = [np.asarray(p) for p in row["image_curves"]]
            reference = [s.cubics for s in gen.glyphs[char].strokes]
            for element, position, indexes in gen.features(char)["parts"]:
                old = [reference[i] for i in indexes]
                actual = [shape[i] for i in indexes]
                self.parts[element, len(indexes)].append(
                    (position, descriptor(old), actual, old, char)
                )
            for i, curve in enumerate(reference):
                self.strokes.append((descriptor([curve]), [shape[i]], [curve], char))

    @staticmethod
    def medoid(rows):
        if len(rows) == 1:
            return rows[0]
        data = [visible_frame([np.asarray(p) for p in r["image_curves"]]) for r in rows]
        costs = np.zeros(len(rows))
        for i in range(len(data)):
            for j in range(i):
                err = chamfer(cdist(data[i], data[j]))
                costs[i] += err
                costs[j] += err
        confidence = np.array([r["confidence"] for r in rows])
        return rows[np.argmin(costs / max(1, len(rows) - 1) + (1 - confidence) * 0.8)]

    def predict(self, char, seed=None):
        if char in self.by_char:
            rows = self.by_char[char]
            # Optional sampling uses actual scans, grouped by writer when possible.
            row = (
                rows[np.random.default_rng(seed).integers(len(rows))]
                if seed is not None
                else self.medoid(rows)
            )
            return [np.asarray(p) for p in row["image_curves"]], {
                "route": "observed",
                "support": len(rows),
                "writer": row["writer"],
                "coverage": 1.0,
                "source_chars": [char],
            }
        return self.assemble(char)

    def assemble(self, char):
        if char in self.assembled:
            return self.assembled[char]
        ref = [s.cubics for s in self.gen.glyphs[char].strokes]
        outputs = [None] * len(ref)
        trusted = np.zeros(len(ref), dtype=bool)
        used = []
        for el, position, indexes in self.gen.features(char)["parts"]:
            candidates = self.parts.get((el, len(indexes)), ())
            if not candidates or len(indexes) == 1:
                continue
            target = [ref[i] for i in indexes]
            query = descriptor(target)

            def rank(x, q=query, slot=position):
                return float(np.mean((x[1] - q) ** 2) ** 0.5) + (x[0] != slot) * 0.055

            best = min(candidates, key=rank)
            if rank(best) > 0.14:
                continue
            for i, curve in zip(
                indexes, transfer(best[2], best[3], target), strict=True
            ):
                outputs[i] = curve
                trusted[i] = True
            used.append(best[-1])
        for i, curve in enumerate(ref):
            if outputs[i] is not None:
                continue
            q = descriptor([curve])

            def ranked(row, query=q):
                return float(np.mean((row[0] - query) ** 2) ** 0.5)

            best = min(self.strokes, key=ranked)
            outputs[i] = transfer(best[1], best[2], [curve])[0]
            trusted[i] = ranked(best) < 0.080
            used.append(best[3])
        result = (
            outputs,
            {
                "route": "recombined",
                "coverage": float(trusted.mean()),
                "trusted": trusted.tolist(),
                "source_chars": sorted(set(used)),
            },
        )
        self.assembled[char] = result
        return result

    def hybrid(self, char, baseline):
        result, info = self.predict(char)
        if info["route"] == "observed":
            return result, info
        active = info["trusted"]
        if not any(active):
            return baseline, {**info, "route": "deformation_fallback"}
        # Two registrations have different point counts. Choose at the stroke level.
        value = [
            b if choose else a
            for a, b, choose in zip(baseline, result, active, strict=True)
        ]
        if valid_variant(quality_signature(baseline), quality_signature(value)):
            return value, {**info, "route": "supported_strokes"}
        # Keep coherent subgroups despite one unreliable template.
        valid = quality_signature(baseline)
        out = baseline.copy()
        kept = 0
        for i, use in enumerate(active):
            if use:
                trial = out.copy()
                trial[i] = value[i]
                if valid_variant(valid, quality_signature(trial)):
                    out = trial
                    kept += 1
        return out, {
            **info,
            "route": "checked_strokes" if kept else "deformation_fallback",
            "coverage": kept / len(out),
        }
