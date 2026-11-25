"""Select and refine curves using outline evidence and width-independent geometry."""
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import medial_axis

from ..geometry import arc_samples, evaluate
from ..phase12.curves import (
    bezier_derivative,
    encode_pairs,
    new_quality_issues,
    quality_signature,
    stroke_breaks,
    warp_glyph,
)
from ..phase12.estimation import SplineRegistration
from ..raster import image_points
from ..stroke_metrics import angle_error, turning

METHODS = ("reference", "direct", "individual", "shared", "hybrid", "chosen")


def common_curves(glyph, curves):
    """Insert knots so methods can be interpolated without moving reference points."""
    output = []
    for stroke, curve in zip(glyph.strokes, curves, strict=True):
        n = len(stroke.cubics)
        breaks = stroke_breaks(n)
        if len(curve) == len(breaks) - 1:
            output.append(curve)
            continue
        if len(curve) != n:
            raise ValueError("Unexpected parameterization for kana candidate")
        t0, t1 = breaks[:-1], breaks[1:]
        parts = np.minimum((((t0+t1)/2)*n).astype(int), n-1)
        points = evaluate(curve, breaks)
        scale = ((t1-t0)/3)[:, None]
        output.append(np.stack((points[:-1], points[:-1] + scale*bezier_derivative(curve, t0, parts),
                                points[1:] - scale*bezier_derivative(curve, t1, parts), points[1:]), axis=1))
    return output


def interpolate(a, b, weight):
    return [x + weight*(y-x) for x, y in zip(a, b, strict=True)]


def smooth_joins(curves, strength=.72):
    """Relax small handle discontinuities while leaving deliberate corners in place."""
    result = []
    for curve in curves:
        fixed = curve.copy()
        for i, (a, b) in enumerate(zip(curve[:-1], curve[1:])):
            incoming, outgoing = a[3]-a[2], b[1]-b[0]
            u, v = np.linalg.norm(incoming), np.linalg.norm(outgoing)
            if min(u, v) < .08:
                continue
            ti, to = incoming/u, outgoing/v
            angle = np.degrees(np.arccos(np.clip(ti @ to, -1, 1)))
            if 8 < angle < 52:
                tangent = (ti + to)/np.linalg.norm(ti + to)
                fixed[i, 2] = a[3] - u*((1-strength)*ti + strength*tangent)
                fixed[i+1, 1] = b[0] + v*((1-strength)*to + strength*tangent)
        result.append(fixed)
    return result


def join_angle(curves):
    per_stroke = [angle_error(c[:-1, 3]-c[:-1, 2], c[1:, 1]-c[1:, 0]) for c in curves if len(c)>1]
    return float(np.mean([v for v in per_stroke if v is not None])) if any(v is not None for v in per_stroke) else 0.


class ShapeScorer:
    def __init__(self, glyph, reference, mask):
        self.reference = quality_signature(reference)
        self.glyph = glyph
        self.mask = mask

    @cached_property
    def observation(self):
        return SplineRegistration(self.glyph, self.mask) if self.mask is not None else None

    def assess(self, curves):
        quality = quality_signature(curves)
        structure = new_quality_issues(self.reference, quality)
        ratios = quality["lengths"] / np.maximum(self.reference["lengths"], .1)
        join = join_angle(curves)
        oscillation = float(np.mean([np.mean(np.abs(np.diff(turning(arc_samples(c, 48))[0]))) for c in curves]))
        violation = (1.1*structure["changed_crossings"] + .85*structure["lost_connections"]
                     + 1.3*structure["changed_self_crossings"] + .50*structure["added_sharp_turns"]
                     + .26*structure["added_reversals"] + 16*quality["outside"]
                     + 1.3*np.sum(np.maximum(0, np.abs(np.log(np.maximum(ratios, .01)))-.62)))
        degenerate = int(np.count_nonzero(quality["lengths"] <= .2))
        raw = {"join_angle": join, "turning_change": oscillation, "outside": quality["outside"],
               "seam_gap": quality["seam_gap"], "degenerate": degenerate, **structure}
        loss = float(violation + .022*join + .8*oscillation + 60*degenerate + 12*quality["seam_gap"])
        if self.observation is not None:
            _, metrics = self.observation.evaluate(curves)
            raw.update({key: metrics[key] for key in ("skeletal_chamfer", "skeleton_to_path_p90",
                        "path_to_skeleton_p90", "endpoint_p90", "outside_ink_fraction")})
            # Coverage constrains legibility and proportions while geometry penalties limit overfitting.
            loss += (metrics["skeletal_chamfer"] + .26*metrics["skeleton_to_path_p90"]
                     + .10*metrics["endpoint_p90"] + 3.1*metrics["outside_ink_fraction"])
        raw["selection_loss"] = loss
        return raw


class MedialRegistration(SplineRegistration):
    """An alternative branch hypothesis from the medial axis of the same outline."""
    def __init__(self, glyph, mask):
        super().__init__(glyph, mask)
        anchors = image_points(medial_axis(mask, rng=0))
        if len(anchors) >= 5:
            self.anchors = anchors
            self.tree = cKDTree(anchors)
            self.axes, self.axis_weight = self.skeleton_tangents()


def refine_ambiguous(scorer, glyph, direct, learned, metric, prior):
    """Try different initial strokes and an alternative skeleton on ambiguous shapes."""
    if metric["skeleton_to_path_p90"] <= 4.7 and prior["confidence"] >= .57:
        return []
    registration = scorer.observation
    alt = MedialRegistration(glyph, scorer.mask)
    start = np.r_[prior["global"], np.ravel(prior["local"])]
    proposals = []
    for fitter, initial in ((registration, learned), (alt, start), (alt, .55*start+.45*learned)):
        fitted = fitter.optimize(initial, start, 22)
        proposals.append(warp_glyph(glyph, fitted[:6], fitted[6:].reshape(len(direct), -1)))
    return proposals


def assessed(candidates, scorer):
    return min(((scorer.assess(curves), name, curves) for name, curves in candidates),
               key=lambda candidate: candidate[0]["selection_loss"])


def choose(glyph, prior, individual, shared, mask):
    reference = common_curves(glyph, [s.cubics for s in glyph.strokes])
    lexical = {"reference": reference, "individual": common_curves(glyph, individual),
               "shared": common_curves(glyph, shared)}
    scorer = ShapeScorer(glyph, reference, mask)
    detail = None
    if prior is not None:
        direct = common_curves(glyph, [np.asarray(c) for c in prior["curves"]])
        direct_metric = scorer.assess(direct)
        learned_shape = interpolate(lexical["individual"], lexical["shared"], .4)
        glob, local = encode_pairs(glyph, learned_shape)
        learned = np.r_[glob, local.ravel()]
        proposals = refine_ambiguous(scorer, glyph, direct, learned, direct_metric, prior)
        # The raw direct method is the independent pre-refinement baseline.
        lexical["direct"] = direct
        hybrids = [("blend", interpolate(direct, learned_shape, weight)) for weight in (.14, .32, .58)]
        hybrids += [("smoothed_direct", smooth_joins(direct))]
        hybrids += [("refit_alternate_skeleton", curves) for curves in proposals]
        hybrid_metric, detail, hybrid = assessed(hybrids, scorer)
        lexical["hybrid"] = hybrid
    scores = {name: scorer.assess(curves) for name, curves in lexical.items()
              if name != "hybrid"}
    if detail is not None:
        scores["hybrid"] = hybrid_metric
    if prior is None:
        # Use a learned style when a missing outline supplies no font evidence.
        candidates = [name for name in ("individual", "shared")
                      if not (scores[name]["degenerate"] or scores[name]["outside"]
                              or scores[name]["changed_crossings"] or scores[name]["lost_connections"]
                              or scores[name]["changed_self_crossings"])] or ["reference"]
    else:
        # A small tolerance keeps the unmodified direct estimate when improvements are negligible.
        candidates = ("direct", "hybrid", "individual", "shared", "reference")
    selected = min(candidates, key=lambda name: scores[name]["selection_loss"] - (.085 if name=="direct" else 0.))
    lexical["chosen"] = lexical[selected]
    scores["chosen"] = scores[selected]
    return selected, detail, lexical, scores
