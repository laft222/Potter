"""Hierarchical, correlated perturbations of the existing ordered Bézier shapes."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline

from ..phase2.model import build_curves, component_apply, predict
from ..phase12.curves import new_quality_issues, quality_signature

LIMIT = 3.0


@dataclass(frozen=True)
class Controls:
    variation: float = 1.0
    stroke_variation: float = 1.0
    component_variation: float = 1.0
    size_variation: float = 1.0
    aspect_variation: float = 1.0
    slant_variation: float = 1.0
    spacing_variation: float = 1.0
    baseline_variation: float = 1.0
    correlation: float = 0.54
    pressure_variation: float = 1.0
    speed_variation: float = 1.0
    neatness: float = 1.0

    def __post_init__(self):
        for key, value in asdict(self).items():
            maximum = (
                0.95 if key == "correlation" else (1.0 if key == "neatness" else LIMIT)
            )
            if not np.isfinite(value) or not 0 <= value <= maximum:
                raise ValueError(f"{key} must be between 0 and {maximum:g}")


def normal(rng, shape):
    return np.clip(rng.normal(size=shape), -2.25, 2.25)


def context(rows, seed, variant, correlation):
    rng = np.random.default_rng(np.random.SeedSequence([seed, variant, 2711]))
    document = normal(rng, 10)
    previous, line = None, None
    for row in rows:
        if line != row["line"]:
            line = row["line"]
            line_bias = normal(rng, 10)
            previous = normal(rng, 10)
        fresh = normal(rng, 10)
        previous = correlation * previous + np.sqrt(1 - correlation**2) * fresh
        yield np.clip(
            previous + correlation * (0.22 * document + 0.32 * line_bias), -2.8, 2.8
        )


def draw_modes(rng, modes, count, uniform):
    matrix = np.asarray(modes)
    shared = normal(rng, (1, len(matrix)))
    independent = normal(rng, (count, len(matrix)))
    return (uniform * shared + np.sqrt(1 - uniform**2) * independent) @ matrix


def spline_delta(nodes, count):
    # A continuous displacement and derivative across the joins of an ordered stroke.
    spline = CubicSpline(np.linspace(0, 1, len(nodes)), nodes, bc_type="natural")
    cuts = np.linspace(0, 1, count + 1)
    values, slope = spline(cuts), spline(cuts, 1) / (3 * count)
    return np.stack(
        (values[:-1], values[:-1] + slope[:-1], values[1:] - slope[1:], values[1:]),
        axis=1,
    )


def affected(reference, candidate):
    invalid = set()
    for pair, count in reference["crossings"].items():
        if candidate["crossings"][pair] != count or (
            reference["connections"][pair] and not candidate["connections"][pair]
        ):
            invalid.update(pair)
    for key in ("self_crossings", "sharp_turns", "turn_reversals"):
        for i, (before, after) in enumerate(
            zip(reference[key], candidate[key], strict=True)
        ):
            if before != after if key == "self_crossings" else after > before:
                invalid.add(i)
    ratio = candidate["lengths"] / np.maximum(reference["lengths"], 0.1)
    invalid.update(np.flatnonzero((ratio < 0.77) | (ratio > 1.27)))
    if candidate["outside"] > reference["outside"] or candidate["seam_gap"] > 1e-6:
        invalid.update(range(len(ratio)))
    return invalid


def repaired(base, delta, reference):
    factor = np.ones(len(base))
    if not any(np.any(d) for d in delta):
        return factor, 0
    # Validate the path to the ceiling once. Repairs only attenuate affected strokes.
    observed = set()
    for _ in range(8):
        invalid = set()
        for amount in (1.0, 0.50, 0.83):
            sample = [
                c + amount * f * d for c, f, d in zip(base, factor, delta, strict=True)
            ]
            invalid.update(affected(reference, quality_signature(sample)))
            if invalid:
                break
        if not invalid:
            return factor, len(observed)
        observed.update(invalid)
        for i in invalid:
            factor[i] = factor[i] * 0.48 if factor[i] > 0.055 else 0.0
    # Recheck in case moving one stroke back changes its neighbors.
    for _ in range(len(base) + 1):
        sample = [c + f * d for c, f, d in zip(base, factor, delta, strict=True)]
        invalid = affected(reference, quality_signature(sample))
        if not invalid:
            return factor, len(observed)
        observed.update(invalid)
        factor[list(invalid)] = 0.0
    return np.zeros(len(base)), len(observed)


class VariationEngine:
    def __init__(self, generator, controls, legacy=False):
        self.generator = generator
        self.controls = controls
        self.legacy = legacy

    @lru_cache(maxsize=192)
    def base_document(self, text, seed, columns):
        return self.generator.document(text, seed, 0, 0.0, columns)[0]

    @lru_cache(maxsize=1024)
    def mean(self, char):
        base, _, _ = self.generator.canonical(char)
        g = self.generator
        if (
            self.controls.neatness < 1
            and char not in g.kana_chars
            and char not in g.punctuation
        ):
            params, local = predict(g.model, g.features(char), g.method, g.adapter)
            faithful, _ = build_curves(g.glyphs[char], params, local, "faithful")
            base = [
                a + (b - a) * self.controls.neatness
                for a, b in zip(faithful, base, strict=True)
            ]
        return base, quality_signature(base)

    @lru_cache(maxsize=8192)
    def field(self, char, seed, variant, index, all_chars):
        g = self.generator
        controls = self.controls
        base, reference = self.mean(char)
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, variant, index, ord(char), 1991])
        )
        desc = g.features(char)
        state = np.asarray(all_chars[index])
        distribution = g.variation
        if char in g.kana_chars:
            kana = np.asarray(g.kana["variation"]["mode_rows"])
            stroke = draw_modes(rng, kana[:, -12:], len(base), 0.57)
            component = np.zeros_like(stroke)
        else:
            component = component_apply(
                desc,
                draw_modes(rng, distribution["component"], len(desc["parts"]), 0.64),
            )
            stroke = draw_modes(rng, distribution["stroke"], len(base), 0.54)
        # Shape priors act on whole smooth paths and component instances.
        # An observed profile supplies the mode amplitudes directly.
        observed = (
            distribution["source"] == "observed_within_writer_and_character"
            and char not in g.kana_chars
        )
        if not observed:
            drift = normal(rng, (len(desc["parts"]), 2)) * 1.20 + state[:2] * 0.28
            component += np.repeat(
                (desc["assignment"] @ drift)[:, None, :], 6, axis=1
            ).reshape(len(base), 12)
            component *= 1.3
            bending = normal(rng, (len(base), 3, 2)) * 0.85
            basis = np.column_stack(
                (np.ones(6), np.linspace(-1, 1, 6), np.sin(np.linspace(0, np.pi, 6)))
            )
            stroke = 1.7 * stroke + np.einsum("ij,sjd->sid", basis, bending).reshape(
                len(base), 12
            )
            stroke += np.tile([0.34 * state[6], 0.34 * state[7]], 6)
        knots = (
            controls.stroke_variation * stroke
            + controls.component_variation * component
        )
        delta = [
            spline_delta(np.clip(k.reshape(6, 2), -6.0, 6.0), len(c))
            for k, c in zip(knots, base, strict=True)
        ]
        # A whole-glyph affine is a separate layer. Shared transforms preserve exact intersections.
        box = np.concatenate([c.reshape(-1, 2) for c in base])
        center = (box.min(axis=0) + box.max(axis=0)) * 0.5
        scale = float(np.clip(0.066 * controls.size_variation * state[2], -0.20, 0.20))
        aspect = float(
            np.clip(0.048 * controls.aspect_variation * state[3], -0.15, 0.15)
        )
        space = float(np.clip(0.095 * controls.slant_variation * state[4], -0.24, 0.24))
        if observed:
            whole = draw_modes(rng, distribution["global"], 1, 0.0)[0] / 109.0
            scale = np.clip(
                0.5 * (whole[2] + whole[3]) * controls.size_variation, -0.20, 0.20
            )
            aspect = np.clip(
                0.5 * (whole[2] - whole[3]) * controls.aspect_variation, -0.15, 0.15
            )
            space = np.clip(whole[4] * controls.slant_variation, -0.24, 0.24)
        matrix = np.array([[scale + aspect, -space * 0.31], [space, scale - aspect]])
        factor, repaired_count = repaired(base, delta, reference)
        return delta, factor, repaired_count, center, matrix

    def document(
        self, text, seed, variant, columns, strength=None, *, shape_only=False
    ):
        controls = self.controls
        strength = controls.variation if strength is None else strength
        if not 0 <= strength <= LIMIT:
            raise ValueError("variation must be between 0 and 3")
        g = self.generator
        if self.legacy:
            return g.document(text, seed, variant, min(2.0, strength), columns)
        original = self.base_document(text, seed, columns)
        if (not strength or not variant) and controls.neatness == 1:
            return deepcopy(original), [
                np.asarray(s["curve_parameters"]["segments"])
                for row in original["glyphs"]
                for s in row["strokes"]
            ]
        doc = deepcopy(original)
        doc.update(
            {
                "variant": variant,
                "strength": strength,
                "variation_source": "phase21_hierarchical",
                "variation_controls": {**asdict(controls), "variation": strength},
                "covariance_source": g.variation["source"],
            }
        )
        states = tuple(
            tuple(x)
            for x in context(doc["glyphs"], seed, variant, controls.correlation)
        )
        previous, right, offset_x = None, None, 0.0
        curves = []
        max_x, max_y = 0.0, 0.0
        for index, (row, state) in enumerate(zip(doc["glyphs"], states, strict=True)):
            char = row["character"]
            base, reference = self.mean(char)
            value, repair_count, amount = base, 0, 0.0
            active = strength if variant else 0.0
            level = active / LIMIT
            if active and char not in g.punctuation:
                delta, factor, repair_count, center, matrix = self.field(
                    char, seed, variant, index, states
                )
                factor = factor.copy()
                for _ in range(len(base) + 1):
                    value = [
                        c + level * f * d
                        for c, f, d in zip(base, factor, delta, strict=True)
                    ]
                    signature = quality_signature(value)
                    problems = affected(reference, signature)
                    if not problems:
                        break
                    factor[list(problems)] = 0.0
                else:
                    value, factor = base, np.zeros(len(base))
                changes = np.array([np.any(np.abs(d) > 1e-7) for d in delta])
                amount = float(np.mean(factor[changes])) if np.any(changes) else 0.0
                for gain in (1.0, 0.55, 0.25):
                    transformed = [
                        c + (c - center) @ (level * gain * matrix) for c in value
                    ]
                    if not affected(reference, quality_signature(transformed)):
                        value = transformed
                        break
            if previous != row["line"]:
                previous, right, offset_x = row["line"], None, 0.0
            origin = np.asarray(row["origin"]).copy()
            if not shape_only:
                offset_x += 4.0 * level * controls.spacing_variation * state[0]
                origin[0] += offset_x
                origin[1] += 3.4 * level * controls.baseline_variation * state[1]
            points = np.concatenate([c.reshape(-1, 2) for c in value])
            # Preserve the original coordinates in shape-only mode.
            if right is not None and not shape_only:
                correction = max(0.0, right + 7 - (origin[0] + points[:, 0].min()))
                origin[0] += correction
                offset_x += correction
            left = origin[0] + points[:, 0].min()
            row.update(
                {
                    "origin": origin.tolist(),
                    "variant_scale": amount,
                    "repaired_strokes": repair_count,
                    "shape_gap": left - right if right is not None else None,
                    "motion_profile": {
                        "pressure": float(
                            np.exp(
                                np.clip(
                                    0.15
                                    * level
                                    * controls.pressure_variation
                                    * state[8],
                                    -0.38,
                                    0.38,
                                )
                            )
                        ),
                        "speed": float(
                            np.exp(
                                np.clip(
                                    0.16 * level * controls.speed_variation * state[9],
                                    -0.40,
                                    0.40,
                                )
                            )
                        ),
                        "contact": float(
                            np.exp(
                                np.clip(
                                    0.12
                                    * level
                                    * controls.pressure_variation
                                    * state[8],
                                    -0.32,
                                    0.32,
                                )
                            )
                        ),
                    },
                }
            )
            signature = quality_signature(value) if value is not base else reference
            row["new_issues"] = new_quality_issues(reference, signature)
            row["outside_cell_fraction"] = signature["outside"]
            row["seam_gap"] = signature["seam_gap"]
            for record, curve in zip(row["strokes"], value, strict=True):
                positioned = curve + origin
                curves.append(positioned)
                record.update(
                    {
                        "start": positioned[0, 0].tolist(),
                        "end": positioned[-1, -1].tolist(),
                        "curve_parameters": {"segments": positioned.tolist()},
                    }
                )
            right = origin[0] + points[:, 0].max()
            max_x, max_y = max(max_x, right), max(max_y, origin[1] + points[:, 1].max())
        index = {
            (g["glyph_index"], s["stroke_id"]): s
            for g in doc["glyphs"]
            for s in g["strokes"]
        }
        for event in doc["pen_events"]:
            if "position" in event:
                s = index[event["glyph_index"], event["stroke_id"]]
                event["position"] = (
                    s["end"] if event["action"] == "lift" else s["start"]
                )
        width, height = doc["coordinate_system"]["size"]
        doc["coordinate_system"]["size"] = [
            max(width, max_x + 20),
            max(height, max_y + 14),
        ]
        return doc, curves
