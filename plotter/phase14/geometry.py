"""Extract motion cues and preserve stroke structure while adjusting Bézier endpoints."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..geometry import arc_samples, evaluate
from ..phase12.curves import quality_signature, valid_variant
from ..phase13.selection import interpolate


def unit(value):
    return value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-12)


def cumulative(points):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


@dataclass(frozen=True)
class Gesture:
    ending: str
    entry_direction: float
    exit_direction: float
    arc_em: float
    turns: tuple


def infer_gesture(curve, em):
    xy = arc_samples(curve, 81)
    t = np.linspace(0, 1, len(xy))
    heading = np.unwrap(np.arctan2(*np.diff(xy, axis=0)[:, ::-1].T))
    heading = gaussian_filter1d(heading, 1.15, mode="nearest")
    angles = np.gradient(heading)
    magnitude = abs(angles)
    # One event per nearby curvature peak. Relative arc windows are glyph-independent.
    peaks = np.flatnonzero((magnitude[1:-1] > magnitude[:-2])
                           & (magnitude[1:-1] >= magnitude[2:]) & (magnitude[1:-1] > .038)) + 1
    turns = []
    for i in sorted(peaks, key=lambda idx: -magnitude[idx]):
        if .11 < t[i] < .95 and all(abs(t[i]-other) > .14 for other in turns):
            turns.append(float(t[i]))
    tail_turn = np.degrees(np.max(abs(heading[-6:].mean() - heading[47:69])))
    final = unit(xy[-1] - xy[-11])
    tail = xy[-1] - xy[-25]
    tail_straightness = np.linalg.norm(tail) / max(1e-9, cumulative(xy[-25:])[-1])
    length = cumulative(xy)[-1] / em
    late_change = np.degrees(abs(heading[-9:].mean() - heading[53:65].mean()))
    revisits = float(np.linalg.norm(xy[:46]-xy[-1], axis=1).min()) < .045*em
    diagonal = abs(final[0]) > .40 and abs(final[1]) > .35
    turning_left = length > .95 and final[0] < -.83 and np.cos(heading[5]) > .65
    if length < .18:
        ending = "dot"
    elif not revisits and tail_turn > 48 and late_change > 37 and (final[1] < -.18 or tail_straightness < .86):
        ending = "hook"
    elif not revisits and length > .39 and tail_straightness > .74 and (diagonal or turning_left) and late_change < 51:
        ending = "sweep"
    else:
        ending = "stop"
    return Gesture(ending, float(heading[3]), float(heading[-4]), float(length), tuple(sorted(turns)))


def endpoint_adjustment(curve, gesture, em, prior_gap):
    stations = [0.]
    for segment in curve:
        stations.append(stations[-1] + cumulative(evaluate(segment[None], np.linspace(0, 1, 12)))[-1])
    length = stations[-1]
    if length < .07*em:
        return curve
    direction = np.array([np.cos(gesture.exit_direction), np.sin(gesture.exit_direction)])
    initial = np.array([np.cos(gesture.entry_direction), np.sin(gesture.entry_direction)])
    end = {"stop": -.035, "hook": .10, "sweep": .21, "dot": -.012}[gesture.ending]
    start = .029 + .026 * min(prior_gap / max(em, 1e-8), 1.)
    normal = np.array([-direction[1], direction[0]])
    bend = {"stop": 0., "hook": -.024, "sweep": -.034, "dot": 0.}[gesture.ending]
    span = np.array(stations) / length
    window = .27 if gesture.ending == "sweep" else .22

    def displacement(t):
        a = np.maximum(1-t/.22, 0.)
        b = np.maximum((t-1+window)/window, 0.)
        offset = (-start*a**3)[..., None]*initial + (end*b**3)[..., None]*direction
        offset += (bend*b*b*(1-b))[..., None]*normal
        return offset, ((3*start/.22*a*a)[..., None]*initial
                        + (3*end/window*b*b)[..., None]*direction
                        + (bend/window*(2*b-3*b*b))[..., None]*normal)

    values, slope = displacement(span)
    scale = (np.diff(span)/3)[:, None]
    limit = min(1.30, em / 8.) * min(1., length/(.30*em))
    delta = np.stack((values[:-1], values[:-1]+slope[:-1]*scale,
                      values[1:]-slope[1:]*scale, values[1:]), axis=1)
    return curve + limit*delta


def adjust_glyph(curves_mm, gestures, mm_per_unit, origin_mm, prior_gaps):
    base = [(c-origin_mm)/mm_per_unit for c in curves_mm]
    target = [endpoint_adjustment(c, gesture, 109*mm_per_unit, gap)
              for c, gesture, gap in zip(curves_mm, gestures, prior_gaps, strict=True)]
    old = quality_signature(base)
    for strength in (1., .65, .35):
        proposed = interpolate(curves_mm, target, strength)
        signature = quality_signature([(c-origin_mm)/mm_per_unit for c in proposed])
        if valid_variant(old, signature):
            return proposed, strength
    return curves_mm, 0.


def split(c):
    a, b, d = (c[:-1]+c[1:])/2
    e, f = (a+b)/2, (b+d)/2
    mid = (e+f)/2
    return np.array((c[0], a, e, mid)), np.array((mid, f, d, c[3]))


def distance_to_segment(points, start, end):
    delta = end-start
    t = np.sum((points-start)*delta, axis=-1)/np.maximum(np.sum(delta*delta, axis=-1), 1e-15)
    return np.linalg.norm(points-(start+np.clip(t, 0, 1)[..., None]*delta), axis=-1)


def flatten(curve, tolerance):
    def visit(c, depth):
        error = distance_to_segment(c[1:3], c[0], c[-1]).max()
        chord = np.linalg.norm(c[-1]-c[0])
        if depth == 18 or (error <= tolerance and chord <= .11):
            return [c[-1]]
        first, second = split(c)
        return visit(first, depth+1) + visit(second, depth+1)

    points = np.array([curve[0, 0], *[p for part in curve for p in visit(part, 0)]])
    return points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]]


def stations(curve, max_segment, tolerance):
    dense = flatten(curve, tolerance*.19)
    distance = cumulative(dense)
    if distance[-1] < 1e-7:
        raise ValueError("Cannot time a zero-length pen stroke")
    count = max(8, int(np.ceil(distance[-1]/max_segment)))
    for _ in range(18):
        ticks = np.linspace(0, distance[-1], count+1)
        xy = np.column_stack([np.interp(ticks, distance, col) for col in dense.T])
        left = np.clip(np.searchsorted(ticks, distance, side="right")-1, 0, count-1)
        error = float(distance_to_segment(dense, xy[left], xy[left+1]).max())
        bound = error + tolerance*.19
        if bound <= tolerance:
            return xy, cumulative(xy), bound
        count = int(np.ceil(count*1.38))+1
    raise ValueError("Could not split a curve to the requested chord tolerance")


def curvature(xy, s):
    directions = unit(np.diff(xy, axis=0))
    turn = np.arctan2(directions[:-1, 0]*directions[1:, 1]-directions[:-1, 1]*directions[1:, 0],
                      np.sum(directions[:-1]*directions[1:], axis=1))
    radius_inverse = 2*np.sin(turn/2)/np.maximum((s[2:]-s[:-2])*.5, 1e-9)
    return np.r_[radius_inverse[0], radius_inverse, radius_inverse[-1]], np.r_[0., turn, 0.]
