"""Kana features from the reference glyph hierarchy and stroke relationship graph."""

from functools import lru_cache

import numpy as np
from scipy.spatial.distance import cdist

from ..geometry import CELL, arc_samples, stroke_descriptor, stroke_family

FEATURE_SETS = ("legacy", "roles", "curves", "full")
FEATURE_VERSION = 1


def norm(v):
    return v / max(1e-6, np.linalg.norm(v))


def normalize_rows(weights):
    return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)


def geometry_features(glyph):
    old = np.array([stroke_descriptor(glyph, i) for i in range(len(glyph.strokes))])
    samples = [arc_samples(stroke.cubics, 19) / CELL for stroke in glyph.strokes]
    centers = np.array([pts.mean(axis=0) for pts in samples])
    low = np.concatenate(samples).min(axis=0)
    high = np.concatenate(samples).max(axis=0)
    span = np.maximum(high-low, .04)
    lengths = np.array([np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() for pts in samples])
    unit_size = np.maximum(lengths, .001)
    weights = np.zeros((len(samples), len(samples)))
    contact = np.zeros_like(weights)
    delta = centers[None] - centers[:, None]
    for i in range(len(samples)):
        for j in range(i+1, len(samples)):
            gap = cdist(samples[i], samples[j]).min()
            weights[i, j] = weights[j, i] = np.exp(-gap/.16)
    for relation in glyph.relationships:
        strength = {"crossing": 1., "connection": .65}.get(relation.kind, 0.)
        i, j = relation.first, relation.second
        contact[i, j] = contact[j, i] = max(contact[i, j], strength)
    near = normalize_rows(weights)
    touch = normalize_rows(contact)
    roles, curves, neighbors, adapt = [], [], [], []
    for i, points in enumerate(samples):
        direction = norm(points[-1]-points[0])
        center = centers[i]
        relative = (center-low)/span - .5
        components = glyph.strokes[i].component_path
        siblings = sum(stroke.component_path == components for stroke in glyph.strokes)
        endpoints = np.r_[(points[0]-low)/span, (points[-1]-low)/span]-.5
        scale_fraction = lengths[i]/max(.01, lengths.sum())
        short = float(lengths[i] < .13)
        axial = abs(direction[1])-abs(direction[0])
        roles.append(np.r_[relative, endpoints, direction, axial, short, scale_fraction,
                           centers.mean(axis=0)-.5, span, np.log(span[0]/span[1])*.25,
                           min(1., len(components)/4), siblings/len(samples),
                           float(np.argmax(lengths)==i), i/max(1, len(samples)-1)])
        segments = np.diff(points, axis=0)
        turning = np.diff(np.unwrap(np.arctan2(segments[:, 1], segments[:, 0])))
        curve_chord = np.linalg.norm(points[-1]-points[0])/unit_size[i]
        normalized = (points - center)/unit_size[i]
        curves.append(np.r_[normalized[[3, 6, 9, 12, 15]].ravel(),
                            norm(segments[:3].mean(axis=0)), norm(segments[-3:].mean(axis=0)),
                            curve_chord, np.clip(turning.sum()/np.pi, -2, 2),
                            np.clip(np.abs(turning).sum()/np.pi, 0, 3)])
        near_offset = near[i] @ delta[i]
        touch_offset = touch[i] @ delta[i]
        crossings = sum(i in (r.first, r.second) and r.kind == "crossing" for r in glyph.relationships)
        connections = sum(i in (r.first, r.second) and r.kind == "connection" for r in glyph.relationships)
        neighbors.append(np.r_[near_offset, touch_offset, min(1, crossings/3), min(1, connections/3),
                               near[i] @ lengths, touch[i] @ lengths, (touch[i] @ centers) if touch[i].sum() else [0, 0]])
        # Continuous role basis used for a writer's residual coefficients.
        adapt.append(np.r_[1., 1.5*relative, .65*direction, .7*axial, .6*(scale_fraction-.35),
                           .5*(i/max(1, len(samples)-1)-.45), .5*short,
                           .45*(curve_chord-.65), .38*(old[i, -1]-.5)])
    roles, curves, neighbors, adapt = map(np.asarray, (roles, curves, neighbors, adapt))
    return {
        "legacy": old, "roles": np.column_stack((old, roles)),
        "curves": np.column_stack((old, roles, curves)),
        "full": np.column_stack((old, roles, curves, neighbors)),
        "adapt": adapt, "near": near, "contact": touch,
        "family": [stroke_family(stroke) for stroke in glyph.strokes],
    }


class FeatureStore:
    def __init__(self, glyphs):
        self.glyphs = glyphs

    @lru_cache(maxsize=512)
    def __call__(self, character):
        return geometry_features(self.glyphs[character])
