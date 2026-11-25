"""Decompose learned displacement, then combine compatible fields before drawing."""

import numpy as np

from ..geometry import CELL, evaluate, glyph_transform
from ..phase12.curves import KNOTS, quality_signature, valid_variant
from ..phase21.model import spline_delta
from .common import variant_of

SHAPE_GROUPS = ("whole", "stroke", "component", "space")


def decompose(g, local, glyph, parts):
    nodes = np.asarray(local).reshape(-1, len(KNOTS), 2)
    center_shift = nodes.mean(axis=(0, 1))
    whole = np.array(g).copy()
    whole[:2] += center_shift
    working = nodes - center_shift
    component = np.zeros_like(nodes)
    if len(parts) > 1:
        for _, _, indexes in parts:
            indexes = list(indexes)
            x = np.stack([evaluate(glyph.strokes[i].cubics, KNOTS) for i in indexes])
            x = (x - x.mean(axis=(0, 1))) / CELL
            design = np.column_stack(
                (np.ones(x.shape[0] * x.shape[1]), x.reshape(-1, 2))
            )
            rhs = working[indexes].reshape(-1, 2)
            ridge = np.diag([0.15, 1.15, 1.15])
            beta = np.linalg.solve(design.T @ design + ridge, design.T @ rhs)
            component[indexes] = (design @ beta).reshape(x.shape)
    residual = working - component
    spacing = np.repeat(residual.mean(axis=1, keepdims=True), len(KNOTS), axis=1)
    return {
        "whole": whole,
        "stroke": residual - spacing,
        "component": component,
        "space": spacing,
    }


class Mixer:
    def __init__(self, engine):
        self.engine = engine

    def fields(self, profile, character):
        gen = self.engine.gen
        split = variant_of(character, gen.glyphs)
        base = split[0] if split else character
        g, local = self.engine.deformation(profile, base, "geometry")
        groups = decompose(g, local, gen.glyphs[base], gen.features(base)["parts"])
        if split:
            more = len(gen.glyphs[character].strokes) - split[2]
            for k in SHAPE_GROUPS[1:]:
                groups[k] = np.pad(groups[k], ((0, more), (0, 0), (0, 0)))
        return groups

    def apply(self, curves, character, grouped, strength, neatness):
        if not any(grouped.values()):
            return curves, 0.0
        count = len(curves)
        affine = np.zeros(6)
        local = np.zeros((count, len(KNOTS), 2))
        for name, options in grouped.items():
            for group_fields, weight in options:
                if name == "whole":
                    affine += weight * group_fields[name]
                else:
                    local += weight * group_fields[name]
        affine = np.clip(affine, -24, 24)
        local = np.clip(local, -14, 14)
        before = quality_signature(curves) if neatness else None
        for gain in dict.fromkeys(
            (1.0, 1.0 - 0.32 * neatness, 1.0 - 0.64 * neatness, 0.18)
        ):
            amount = strength * gain
            new = [
                glyph_transform(c, affine * amount) + amount * spline_delta(d, len(c))
                for c, d in zip(curves, local, strict=True)
            ]
            if not neatness or valid_variant(before, quality_signature(new)):
                return new, float(amount)
        return curves, 0.0
