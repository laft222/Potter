"""Multistart ordered central-curve estimates from static outlines."""

import numpy as np
from scipy.linalg import lstsq
from scipy.spatial import cKDTree

from ..fitting import SkeletonRegistration
from ..geometry import arc_samples, evaluate, global_design
from ..raster import at_points
from ..stroke_data import estimate_centerline, skeletal_summary
from .curves import (
    KNOTS,
    LOCAL_SIZE,
    encode_pairs,
    field_basis,
    new_quality_issues,
    quality_signature,
    warp_glyph,
)


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-7)


class SplineRegistration:
    """Alternating weighted correspondences and a regularized linear spline fit."""

    def __init__(self, glyph, mask):
        self.glyph = glyph
        self.mask = mask.astype(float)
        registration = SkeletonRegistration(glyph, mask)
        self.anchors = registration.anchors
        self.tree = registration.anchor_tree
        self.points = registration.reference
        self.slices = []
        self.count = len(glyph.strokes)
        self.design = np.zeros((len(self.points), 2, 6 + self.count*LOCAL_SIZE))
        self.design[:, :, :6] = global_design(self.points)
        at = 0
        for i, stroke in enumerate(glyph.strokes):
            region = slice(at, at+len(stroke.points))
            columns = 6 + i*LOCAL_SIZE
            basis = field_basis(stroke.times)
            self.design[region, 0, columns:columns+LOCAL_SIZE:2] = basis
            self.design[region, 1, columns+1:columns+LOCAL_SIZE:2] = basis
            self.slices.append(region)
            at = region.stop
        self.source_quality = quality_signature([s.cubics for s in glyph.strokes])
        self.axes, self.axis_weight = self.skeleton_tangents()
        self.reg, self.relation = self.regularizers()

    def skeleton_tangents(self):
        indices = self.tree.query(self.anchors, k=min(7, len(self.anchors)))[1]
        neighbors = self.anchors[indices]
        if neighbors.ndim == 2:
            return np.zeros_like(self.anchors), np.zeros(len(self.anchors))
        centered = neighbors - neighbors.mean(axis=1, keepdims=True)
        moment = np.einsum("nki,nkj->nij", centered, centered)
        eigen, vectors = np.linalg.eigh(moment)
        quality = (eigen[:, 1] - eigen[:, 0])/np.maximum(eigen.sum(axis=1), 1e-7)
        return vectors[:, :, 1], quality

    def regularizers(self):
        # Each equation expresses a geometric prior, independent of pen width.
        prior = np.diag([.48, .48, .75, .75, 1.05, 1.05, *([.69]*(self.count*LOCAL_SIZE))])
        # Difference the same coordinate between adjacent knots.
        accelerations = np.diff(np.eye(LOCAL_SIZE).reshape(len(KNOTS), 2, LOCAL_SIZE), n=2, axis=0)
        accelerations = accelerations.reshape(-1, LOCAL_SIZE)*1.32
        extra = []
        for i in range(self.count):
            row = np.zeros((len(accelerations), prior.shape[1]))
            row[:, 6+i*LOCAL_SIZE:6+(i+1)*LOCAL_SIZE] = accelerations
            extra.extend(row)
        relations = []
        for r in self.glyph.relationships:
            if r.kind == "relative_position":
                continue
            row = np.zeros((2, prior.shape[1]))
            for i, t, sign in ((r.first, r.t_first, 1), (r.second, r.t_second, -1)):
                col = 6+i*LOCAL_SIZE
                row[0, col:col+LOCAL_SIZE:2] = sign*field_basis(t)
                row[1, col+1:col+LOCAL_SIZE:2] = sign*field_basis(t)
            relations.extend(row * (1.4 if r.kind == "crossing" else 1.0))
        return np.vstack((prior, extra)), np.array(relations).reshape(-1, prior.shape[1])

    def match(self, points):
        distances, indices = self.tree.query(points, k=min(5, len(self.anchors)))
        if indices.ndim == 1:
            return distances, indices
        tangents = np.concatenate([unit(np.gradient(points[sl], axis=0)) for sl in self.slices])
        agreement = np.abs(np.einsum("ni,nki->nk", tangents, self.axes[indices]))
        cost = distances**2 + 2.3*self.axis_weight[indices]*(1-agreement)
        selected = np.argmin(cost, axis=1)
        rr = np.arange(len(points))
        return distances[rr, selected], indices[rr, selected]

    def optimize(self, start, prior, steps):
        params = start.copy()
        for _ in range(steps):
            points = self.points + self.design @ params
            forward, nearest = self.match(points)
            reverse, inverse = cKDTree(points).query(self.anchors)
            w1 = np.sqrt(np.minimum(1, 5/np.maximum(forward, 1e-8)))
            w2 = np.sqrt(.95*len(points)/len(self.anchors) * np.minimum(1, 9/np.maximum(reverse, 1e-8)))
            matrix = np.vstack(((self.design*w1[:, None, None]).reshape(-1, len(params)),
                                (self.design[inverse]*w2[:, None, None]).reshape(-1, len(params)),
                                self.reg, self.relation, np.eye(len(params))*.26))
            rhs = np.r_[((self.anchors[nearest]-self.points)*w1[:, None]).ravel(),
                        ((self.anchors-self.points[inverse])*w2[:, None]).ravel(),
                        np.zeros(len(self.reg)+len(self.relation)), prior*.26]
            fitted = np.clip(lstsq(matrix, rhs, lapack_driver="gelsy")[0], -48, 48)
            step = .76*(fitted-params)
            params += step
            if np.linalg.norm(step, ord=np.inf) < .095:
                break
        return params

    def evaluate(self, curves):
        points = np.concatenate([arc_samples(c, max(12, min(160, int(1.05*len(s.points)))))
                                 for s, c in zip(self.glyph.strokes, curves)])
        forward = self.tree.query(points)[0]
        reverse = cKDTree(points).query(self.anchors)[0]
        metrics = skeletal_summary(forward, reverse)
        endpoints = np.concatenate([curve[[0, -1], [0, -1]] for curve in curves])
        metrics["endpoint_p90"] = float(np.quantile(self.tree.query(endpoints)[0], .9))
        metrics["outside_ink_fraction"] = float(np.mean(at_points(self.mask, points) < .5))
        problems = new_quality_issues(self.source_quality, quality_signature(curves))
        metrics.update(problems)
        score = (metrics["skeletal_chamfer"] + .20*metrics["skeleton_to_path_p90"]
                 + .12*metrics["path_to_skeleton_p90"] + .035*metrics["endpoint_p90"]
                 + 2.6*metrics["outside_ink_fraction"] + .14*problems["changed_crossings"]
                 + .14*problems["changed_self_crossings"] + .09*problems["added_sharp_turns"]
                 + .06*problems["added_reversals"])
        return score, metrics

    def perturb(self, base):
        points = self.points + self.design @ base
        reverse, nearest = cKDTree(points).query(self.anchors)
        # Select the stroke nearest uncovered skeleton points. Each alternative
        # tries a wider initial shape, preserving the order and stroke count.
        error = np.maximum(0, reverse-3)
        mass = [error[(nearest >= s.start) & (nearest < s.stop)].sum() for s in self.slices]
        index = int(np.argmax(mass))
        stroke = self.glyph.strokes[index]
        columns = slice(6+index*LOCAL_SIZE, 6+(index+1)*LOCAL_SIZE)
        relative = evaluate(stroke.cubics, KNOTS)-stroke.center
        for spread in ((.48, .48), (.66, -.05), (-.04, .58)):
            guess = base.copy()
            guess[columns] += (relative*spread).ravel()
            yield guess


def estimates(glyph, mask, iterations, clipped=False, coarse=None):
    if coarse is None:
        old, prior_curves, _, _ = estimate_centerline(glyph, mask, iterations, clipped=clipped)
        global_prior, local_prior = old.global_params, old.local_params
        prior_confidence = old.confidence
    else:
        prior_curves, global_prior, local_prior, prior_confidence = coarse
    g, v = encode_pairs(glyph, prior_curves, aligned=True, global_params=global_prior)
    reg = SplineRegistration(glyph, mask)
    initial = np.r_[g, v.ravel()]
    prior_score, prior_metrics = reg.evaluate(prior_curves)
    best = (prior_score, prior_metrics, g, v, prior_curves, "regularized-template")
    starts = [initial]
    if prior_metrics["skeleton_to_path_p90"] > 4.8:
        starts.extend(reg.perturb(initial))
    for start in starts:
        fitted = reg.optimize(start, initial, iterations + 3)
        global_params = fitted[:6]
        local = fitted[6:].reshape(-1, LOCAL_SIZE)
        curves = warp_glyph(glyph, global_params, local)
        score, diagnostics = reg.evaluate(curves)
        if score < best[0]:
            best = score, diagnostics, global_params, local, curves, "ordered-spline"
    score, diagnostic, global_params, local, curves, method = best
    coverage = diagnostic["skeleton_covered_within_3"]
    confidence = float(np.exp(-diagnostic["skeletal_chamfer"]/4.5-diagnostic["skeleton_to_path_p90"]/24)
                       * np.sqrt(coverage))
    if clipped:
        confidence *= .7
    return {
        "method": method, "confidence": confidence, "diagnostic": diagnostic, "stage11": prior_metrics,
        "score": score, "stage11_score": prior_score, "clipped": clipped, "starts": len(starts),
        "global": global_params.tolist(), "local": local.tolist(),
        "curves": [c.tolist() for c in curves],
        "stage11_geometry": {"global": global_prior.tolist(), "local": local_prior.tolist(),
                             "confidence": prior_confidence},
    }
