"""Fit the writer's outline with template-ordered and regularized pen curves."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import lstsq
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .geometry import CELL, WIDTH_KNOTS, deform, evaluate, global_design, stroke_design
from .raster import MaskTarget, at_points, binary_render, image_points, iou


@dataclass(frozen=True)
class Fit:
    global_params: np.ndarray
    local_params: np.ndarray
    radii: np.ndarray
    confidence: float
    metrics: dict
    warnings: tuple[str, ...]

    def to_dict(self):
        return {"global": self.global_params.tolist(), "local": self.local_params.tolist(),
                "radii": self.radii.tolist(), "confidence": self.confidence,
                "metrics": self.metrics, "warnings": list(self.warnings)}

    @classmethod
    def from_dict(cls, data):
        return cls(np.array(data["global"]), np.array(data["local"]), np.array(data["radii"]),
                   data["confidence"], data["metrics"], tuple(data["warnings"]))


class SkeletonRegistration:
    def __init__(self, glyph, mask):
        self.glyph = glyph
        skeleton = skeletonize(mask)
        self.anchors = image_points(skeleton)
        if not len(self.anchors):
            raise ValueError("Writer glyph has no usable skeleton")
        self.anchor_tree = cKDTree(self.anchors)
        self.reference = np.concatenate([stroke.points for stroke in glyph.strokes])
        self.column_count = 6 + 8 * len(glyph.strokes)
        self.design = np.zeros((len(self.reference), 2, self.column_count))
        self.design[:, :, :6] = global_design(self.reference)
        offset = 0
        for i, stroke in enumerate(glyph.strokes):
            count = len(stroke.points)
            self.design[offset:offset+count, :, 6+8*i:14+8*i] = stroke_design(
                stroke, stroke.points, stroke.times)
            offset += count
        self.relation_rows = self.structure_rows()

    def structure_rows(self):
        rows = []
        for r in self.glyph.relationships:
            row = np.zeros((2, self.column_count))
            for index, t, sign in ((r.first, r.t_first, 1), (r.second, r.t_second, -1)):
                stroke = self.glyph.strokes[index]
                point = evaluate(stroke.cubics, [t])
                row[:, 6+8*index:14+8*index] = sign * stroke_design(stroke, point, np.array([t]))[0]
            weight = {"crossing": 2.7, "connection": 2.0, "relative_position": .48}[r.kind]
            rows.extend(weight * row)
        return np.array(rows).reshape(-1, self.column_count)

    def initial(self):
        values = np.zeros(self.column_count)
        lo = self.reference.min(axis=0)
        hi = self.reference.max(axis=0)
        bounds = np.quantile(self.anchors, [0, 1], axis=0)
        scale = np.clip((bounds[1] - bounds[0]) / np.maximum(hi - lo, 8), .65, 1.55)
        values[:2] = bounds.mean(axis=0) - ((lo + hi) / 2 - CELL / 2) * scale - CELL / 2
        values[2:4] = CELL * (scale - 1)
        return values

    def optimize(self, start, level, iterations):
        count = len(self.glyph.strokes)
        local_size = (0, 4, 8)[level]
        active = np.r_[np.arange(6), (6 + 8*np.arange(count)[:, None] + np.arange(local_size)).ravel()]
        design = self.design[:, :, active]
        current = start[active].copy()
        # Absolute priors regularize underdetermined affine and curve degrees of freedom.
        reg = np.array([.45, .45, .56, .56, 1.15, 1.15,
                        *([1.55, 1.55, .78, .78, .55, .55, .55, .55] * count)])
        penalty = np.diag(reg[active])
        relation_penalty = self.relation_rows[:, active] * (1 if level == 2 else .65)
        limits = np.array([27, 27, 48, 48, 35, 35, *([24, 24, 44, 44, 45, 45, 45, 45] * count)])
        for _ in range(iterations):
            points = self.reference + (design @ current)
            distances, indices = self.anchor_tree.query(points)
            reverse_dist, reverse_indices = cKDTree(points).query(self.anchors)
            # Robust symmetric registration uses outline-derived skeletal evidence.
            wf = np.sqrt(np.minimum(1., 6 / np.maximum(distances, 1e-6)))
            wr = np.sqrt(.83 * len(points) / len(self.anchors)
                         * np.minimum(1., 7 / np.maximum(reverse_dist, 1e-6)))
            a = np.vstack(((design * wf[:, None, None]).reshape(-1, len(active)),
                           (design[reverse_indices] * wr[:, None, None]).reshape(-1, len(active)),
                           penalty, relation_penalty))
            b = np.concatenate((
                ((self.anchors[indices] - self.reference) * wf[:, None]).ravel(),
                ((self.anchors - self.reference[reverse_indices]) * wr[:, None]).ravel(),
                np.zeros(len(active) + len(relation_penalty)),
            ))
            best = lstsq(a, b, lapack_driver="gelsy")[0]
            best = np.clip(best, -limits[active], limits[active])
            if np.max(abs(best - current)) < .12:
                current = best
                break
            current = .28 * current + .72 * best
        result = np.zeros(self.column_count)
        result[active] = current
        return result

    def candidates(self, iterations):
        affine = self.optimize(self.initial(), 0, max(5, iterations // 2))
        geometric = self.optimize(affine, 1, max(5, iterations // 2))
        nonlinear = self.optimize(geometric, 2, iterations)
        return affine, geometric, .40 * geometric + .60 * nonlinear, nonlinear

    def distances(self, params):
        points = self.reference + self.design @ params
        forward = self.anchor_tree.query(points)[0]
        reverse = cKDTree(points).query(self.anchors)[0]
        return forward, reverse


class OutlineFit(SkeletonRegistration):
    def __init__(self, glyph, mask):
        super().__init__(glyph, mask)
        self.target = MaskTarget(mask)

    def fit_radii(self, curves):
        profiles = []
        for curve in curves:
            t = np.linspace(0, 1, 41)
            inside = at_points(self.target.inside, evaluate(curve, t))
            values = np.maximum(.65, inside - .22)
            valid = np.flatnonzero(inside >= 1.0)
            if len(valid):
                interp = np.interp(np.arange(len(t)), valid, values[valid])
                # Interior gaps retain a width estimated from the same stroke.
                values = np.where(inside < 1, interp, values)
            else:
                values = np.full(len(t), 1.55)
            radii = np.interp(WIDTH_KNOTS, t, gaussian_filter1d(values, 1.65))
            profiles.append(np.clip(radii, .65, 10))
        return np.array(profiles)

    def measure(self, params, width_scales):
        local = params[6:].reshape(-1, 8)
        curves = [deform(stroke, params[:6], p) for stroke, p in zip(self.glyph.strokes, local)]
        radii = self.fit_radii(curves)
        score, prediction, fitted_radii = -1, None, None
        for scale in width_scales:
            candidate = np.clip(radii * scale, .60, 11)
            mask = binary_render(curves, candidate, self.target.resolution)
            overlap = iou(mask, self.target.mask)
            if overlap > score:
                score, prediction, fitted_radii = overlap, mask, candidate
        forward, reverse = self.distances(params)
        return score, prediction, fitted_radii, forward, reverse

    def run(self, iterations, threshold, clipped=False):
        candidates = self.candidates(iterations)
        affine, geometric = candidates[:2]
        # Select a rendered fit, with a small penalty for missing skeletal coverage.
        best_score = -np.inf
        for params in candidates:
            result = self.measure(params, (.88, 1.03, 1.18, 1.34))
            overlap, _, _, forward, reverse = result
            score = overlap - .004 * (forward.mean() + reverse.mean())
            if score > best_score:
                best_score, chosen, selected = score, params, result
        overlap, render, radii, forward, reverse = selected
        confidence = float(np.clip(overlap * np.exp(-np.quantile(reverse, .9) / 24), 0, 1))
        warnings = []
        if clipped:
            warnings.append("writer_outline_clipped_by_cell")
            confidence *= .7
        if confidence < threshold:
            warnings.append("low_alignment_confidence")
        if np.quantile(reverse, .9) > 9:
            warnings.append("template_does_not_cover_parts_of_writer_outline")
        if np.quantile(forward, .9) > 8:
            warnings.append("template_path_leaves_writer_centerline_proxy")
        metrics = self.target.compare(render)
        metrics.update({
            "affine_fit_iou": self.measure(affine, (1.03,))[0],
            "geometric_fit_iou": self.measure(geometric, (1.03,))[0],
            "skeletal_chamfer_proxy": float((forward.mean() + reverse.mean()) / 2),
            "uncovered_skeleton_p90": float(np.quantile(reverse, .9)),
        })
        return Fit(chosen[:6], chosen[6:].reshape(-1, 8), radii, confidence, metrics, tuple(warnings))
