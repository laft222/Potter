"""Additive document layout, writer-feature composition, and trajectory export."""

from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from ..data import Reference, digest, read_json
from ..geometry import Stroke
from ..phase12.outputs import stroke_record
from ..phase23.geometry import polyline
from ..phase24.model import StyleEngine
from ..phase24.service import factor
from .common import EXTRAS, SMALL, bounds, category, clean, cloud, variant_of
from .layout import optical_distance, predict_gap, spacing_measurement
from .marks import apply_marks, separate_marks
from .shape import SHAPE_GROUPS, Mixer

GROUPS = (*SHAPE_GROUPS, "script", "layout", "marks", "rhythm")
# Reference punctuation where KanjiVG has no entry. Glyph drawings are pen trajectories, not masks.
NAKED = {
    "「": [[(59, 25), (36, 25), (36, 77)]],
    "」": [[(38, 84), (62, 84), (62, 32)]],
    "『": [[(65, 24), (33, 24), (33, 80)], [(57, 33), (42, 33), (42, 70)]],
    "』": [[(38, 85), (70, 85), (70, 29)], [(46, 76), (61, 76), (61, 37)]],
    "(": [[(65, 20), (58, 31), (53, 45), (52, 57), (55, 72), (63, 85)]],
    ")": [[(43, 20), (50, 31), (55, 45), (56, 57), (53, 72), (45, 85)]],
    ":": [[(53, 39), (54, 42)], [(53, 66), (54, 69)]],
    "+": [[(35, 54), (72, 54)], [(54, 34), (54, 73)]],
    "-": [[(36, 54), (72, 54)]],
    "−": [[(36, 54), (72, 54)]],
    "/": [[(70, 26), (39, 84)]],
}


def mark_delta(record):
    if record["delta"] is None:
        return None
    n = record["count"]
    return np.asarray(record["delta"]) * n / (n + 5)


def rotate(curve, quarter=1):
    pivot = np.array([54.5, 54.5])
    matrix = np.array([[0.0, 1.0], [-1.0, 0.0]]) * quarter
    return (curve - pivot) @ matrix + pivot


class Composer:
    def __init__(self, studio, folder, phase24=None):
        self.studio = studio
        self.folder = Path(folder)
        self.phase24 = Path(phase24) if phase24 else self.folder.parent / "phase2.4"
        self.gen = studio.generator("klee")
        self.mixer = Mixer(StyleEngine(self.gen))
        self.glyphs = dict(self.gen.glyphs)
        with Reference(self.gen.plan.phase14.source.previous.base.reference) as ref:
            for c in EXTRAS:
                if c not in self.glyphs and ref.has(c):
                    self.glyphs[c] = ref.read(c)
        for c, paths in NAKED.items():
            if c not in self.glyphs:
                source = {
                    "name": "Plotter punctuation reference",
                    "license": "project-authored reference",
                }
                strokes = tuple(
                    Stroke(f"ref-{ord(c):04x}-{i + 1}", None, (), polyline(p))
                    for i, p in enumerate(paths)
                )
                from ..geometry import Glyph

                self.glyphs[c] = Glyph(c, strokes, (), source)
        self.meta = read_json(self.folder / "profiles" / "index.json")
        self.profiles = {}

    def profile(self, key):
        if key in self.profiles:
            return self.profiles[key]
        entry = self.meta["writers"][key]
        profile_path = self.folder / "profiles" / (key + ".json")
        p = read_json(profile_path)
        profile_digest = digest(profile_path)
        learn_path = self.phase24 / entry["phase24_profile"]
        learn = read_json(learn_path)
        if (
            profile_digest != entry.get("phase25_sha256", profile_digest)
            or digest(learn_path) != entry["phase24_sha256"]
            or learn["baseline_sha256"] != self.gen.model_hash
        ):
            raise ValueError("Referenced writer model or its baseline has changed")
        value = {**p, "learned": learn, "sha256": profile_digest}
        self.profiles[key] = value
        return value

    def weights(self, recipe):
        if not isinstance(recipe, dict) or set(recipe) - set(GROUPS):
            raise ValueError("Unknown writer feature group")
        out = {}
        for g, mix in recipe.items():
            if not isinstance(mix, dict) or set(mix) - set(self.meta["writers"]):
                raise ValueError("Unknown writer profile")
            weights = {p: factor(w, 1.0) for p, w in mix.items()}
            mass = sum(weights.values())
            out[g] = {p: w / max(1.0, mass) for p, w in weights.items() if w > 0}
        return out

    def _average(self, recipe, group, lookup):
        data = [(lookup(self.profile(p)), w) for p, w in recipe.get(group, {}).items()]
        used = [(v, w) for v, w in data if v is not None]
        if not used:
            return None, 0.0
        amount = sum(w for _, w in used)
        return sum(np.asarray(x) * w for x, w in used) / amount, amount

    def _style(self, char, curves, recipe, force, guard):
        if char not in self.gen.glyphs or char in self.gen.punctuation:
            return curves, 0.0, None
        shared = {}
        for name in SHAPE_GROUPS:
            for p in recipe.get(name, {}):
                if p not in shared:
                    shared[p] = self.mixer.fields(self.profile(p)["learned"], char)
        grouped = {
            g: [(shared[p], w) for p, w in recipe.get(g, {}).items()]
            for g in SHAPE_GROUPS
        }
        if force:
            curves, amount = self.mixer.apply(curves, char, grouped, force, guard)
        else:
            amount = 0.0
        split = variant_of(char, self.gen.glyphs)
        report = None
        if split and recipe.get("marks") and force:
            _, kind, _ = split
            delta, weight = self._average(
                recipe, "marks", lambda p: mark_delta(p["marks"][kind])
            )
            ref = [s.cubics for s in self.gen.glyphs[char].strokes]
            curves = apply_marks(curves, ref, split, delta, force * weight, bool(guard))
            report = {
                "type": kind,
                "learned": delta is not None,
                "support": {
                    w: {
                        k: self.profile(w)["marks"][kind][k]
                        for k in ("count", "writers", "source")
                    }
                    for w in recipe["marks"]
                },
            }
        return curves, amount, report

    def render(self, payload):
        raw = payload.get("text", "")
        if not isinstance(raw, str) or len(raw) > 220:
            raise ValueError("Use text up to 220 characters")
        text = clean(raw)
        direction = payload.get("direction", "horizontal")
        if direction not in {"horizontal", "vertical"}:
            raise ValueError("Unknown writing direction")
        keep = payload.get("recipe", {})
        recipe = self.weights(keep)
        strength = factor(payload.get("strength", 1.0), 1.7)
        layout_strength = factor(payload.get("placement", 1.0))
        neatness = factor(payload.get("neatness", 1.0))
        variation = factor(payload.get("variation", 0.35), 3.0)
        seed = payload.get("seed", 22526)
        columns = payload.get("columns", 24)
        visible = [c for c in text if c not in " \n　"]
        missing = sorted(set(visible) - self.glyphs.keys())
        if missing or not visible:
            raise ValueError("No stroke reference for: " + "".join(missing))
        substitute = "".join(
            c if c in self.gen.glyphs or c in " \n　" else "。" for c in text
        )
        doc = self.studio.generate(
            {
                "text": substitute,
                "seed": seed,
                "variant": 1 if variation else 0,
                "columns": columns,
                "preset": "natural",
                "controls": {"variation": variation, "neatness": neatness},
            }
        )["document"]
        if direction == "horizontal" and not strength and substitute == text:
            return doc
        return self._compose(
            doc,
            text,
            visible,
            recipe,
            strength,
            layout_strength,
            neatness,
            direction,
            variation,
            seed,
        )

    def _compose(
        self,
        doc,
        text,
        visible,
        recipe,
        strength,
        placement,
        neatness,
        direction,
        variation,
        seed,
    ):
        vertical = direction == "vertical"
        axis = int(vertical)
        gap_coeff, gap_amount = self._average(
            recipe, "layout", lambda p: p["gap_model"]
        )
        line_pitch, _ = self._average(
            recipe, "layout", lambda p: p["layout"]["line_pitch"]
        )
        baseline_dev, _ = self._average(
            recipe, "rhythm", lambda p: p["layout"]["baseline_residual_std"]
        )
        slope, _ = self._average(recipe, "layout", lambda p: p["layout"]["slope"])
        indent, _ = self._average(recipe, "layout", lambda p: p["layout"]["indent"])
        rho, rhythm_weight = self._average(
            recipe, "rhythm", lambda p: p["layout"]["neighbor_height_rho"]
        )
        size_controls = {
            kind: self._average(
                recipe,
                "script",
                lambda p, k=kind: p["layout"]["script_ink_height"].get(k),
            )
            for kind in (
                "kanji",
                "hiragana",
                "katakana",
                "small",
                "punct",
                "latin",
                "digit",
            )
        }
        factor_layout = min(1.0, placement * strength * gap_amount)
        adjusted = bool(factor_layout or vertical)
        rng = np.random.default_rng(seed)
        previous, previous_glyph, previous_classic = None, None, None
        drift_state = 0.0
        updates = []
        observers = []
        for glyph, c in zip(doc["glyphs"], visible, strict=True):
            src_glyph = self.glyphs[c]
            origin = np.asarray(glyph["origin"], float)
            if c == glyph["character"]:
                paths = [
                    np.asarray(s["curve_parameters"]["segments"]) - origin
                    for s in glyph["strokes"]
                ]
            else:
                paths = [s.cubics.copy() for s in src_glyph.strokes]
            classic = cloud(paths, 32) + origin
            ctype = category(c)
            new, amount, mark = self._style(c, paths, recipe, strength, neatness)
            actual_ratio, weight = size_controls[ctype]
            if actual_ratio is not None and placement and strength and ctype != "punct":
                box = bounds(cloud(new))
                # Blend toward observed ink height referenced to the measured kanji em.
                glyph_height = max(np.ptp(box, axis=0)[1], 4.0)
                gain = np.clip(actual_ratio * 80 / glyph_height, 0.68, 1.24)
                gain = 1 + min(1.0, strength * placement * weight) * (gain - 1)
                center = box.mean(axis=0)
                new = [center + (part - center) * gain for part in new]
            if rhythm_weight and variation:
                if previous_glyph is None or previous_glyph["line"] != glyph["line"]:
                    drift_state = 0.0
                coefficient = float(rho)
                drift_state = coefficient * drift_state + np.sqrt(
                    1 - coefficient**2
                ) * np.clip(rng.normal(), -2, 2)
                # This is adjacent-size evidence. Keep Phase 2.1's within-glyph variation separate.
                scale = 1 + np.clip(
                    drift_state * 0.027 * strength * rhythm_weight * variation,
                    -0.1,
                    0.1,
                )
                center = bounds(cloud(new)).mean(0)
                new = [center + (part - center) * scale for part in new]
            if mark and neatness:
                new = separate_marks(new, variant_of(c, self.gen.glyphs))
            if vertical:
                if c in "ー「」『』()":
                    new = [rotate(v) for v in new]
                if c in "、。":
                    p = bounds(cloud(new)).mean(0)
                    new = [v - p + [76.0, 34.0] for v in new]
                if c in SMALL:
                    new = [v + [11.0, -12.0] for v in new]
            points = cloud(new, 32)
            box = bounds(points)
            if adjusted:
                line = glyph["line"]
                pitch = (
                    float(np.clip(line_pitch, 99, 182))
                    if line_pitch is not None
                    else 116.0
                )
                baseline = origin[1] - line * 115.0
                if vertical:
                    pitch = 119.0 + factor_layout * (pitch - 119.0)
                    origin = np.array([-line * pitch, origin[0]])
                else:
                    pitch = 115.0 + factor_layout * (pitch - 115.0)
                    origin[1] = baseline + line * pitch
                if rhythm_weight and baseline_dev is not None:
                    origin[1 - axis] += (
                        np.clip(float(baseline_dev) * 80, 0.0, 5.0)
                        * drift_state
                        * variation
                        * strength
                        * rhythm_weight
                        * placement
                    )
                same = previous_glyph and previous_glyph["line"] == line
                if same:
                    blank = max(0, glyph["column"] - previous_glyph["column"] - 1)
                    preferred = (
                        11.0
                        if vertical
                        else max(4.0, optical_distance(previous_classic, classic)[0])
                    )
                    if gap_coeff is not None:
                        learned = predict_gap(
                            gap_coeff,
                            previous_glyph["character"],
                            c,
                            (
                                previous_glyph["width"] / 80,
                                np.ptp(box, axis=0)[axis] / 80,
                            ),
                        )
                        preferred = (
                            1 - factor_layout
                        ) * preferred + factor_layout * learned
                    preferred += blank * 32
                    if not vertical and slope is not None:
                        origin[1] += (
                            np.clip(slope, -0.085, 0.085)
                            * factor_layout
                            * (previous_glyph["position"] - 30.0)
                        )
                    # Solve translation in the writing direction from a common cross-section.
                    position = points + origin
                    optical, minimum, count = optical_distance(previous, position, axis)
                    move = (
                        max(preferred - optical, 3.3 - minimum)
                        if count
                        else preferred - optical
                    )
                    origin[axis] += move
                else:
                    pad = (
                        float(np.clip(indent, 0, 25)) * factor_layout
                        if indent is not None and line > 0
                        else 0.0
                    )
                    origin[axis] = 23.0 + pad + glyph["column"] * 32.0 - box[0, axis]
            positioned = [c + origin for c in new]
            outline = points + origin
            if previous_glyph and glyph["line"] == previous_glyph["line"]:
                g, minimum, sections, guide = spacing_measurement(
                    previous, outline, axis
                )
                observers.append(
                    {
                        "left": previous_glyph["index"],
                        "right": glyph["glyph_index"],
                        "optical_gap": g,
                        "tightest_gap": minimum,
                        "shared_strips": sections,
                        "guide": guide,
                    }
                )
            center = bounds(points).mean(0)
            if mark:
                mark["indices"] = list(
                    range(
                        len(src_glyph.strokes)
                        - (2 if mark["type"] == "dakuten" else 1),
                        len(src_glyph.strokes),
                    )
                )
            glyph["phase25_writer_training"] = {
                w: (
                    "seen"
                    if c in self.profile(w)["learned"]["trained_characters"]
                    else "unseen"
                )
                for w in dict.fromkeys(w for mix in recipe.values() for w in mix)
            }
            if c not in self.gen.glyphs:
                glyph["training_status"] = "reference_extension"
            glyph.update(
                {
                    "character": c,
                    "origin": origin.tolist(),
                    "phase25_shape_applied": amount,
                    "phase25_mark": mark,
                    "phase25_category": ctype,
                    "phase25_center": (center + origin).tolist(),
                }
            )
            updates.append((glyph, src_glyph, positioned))
            previous = outline
            previous_glyph = {
                "line": glyph["line"],
                "column": glyph["column"],
                "character": c,
                "index": glyph["glyph_index"],
                "position": float(origin[axis]),
                "width": np.ptp(box, axis=0)[axis],
            }
            previous_classic = classic
        limits = bounds(cloud([p for _, _, seq in updates for p in seq], 10))
        offset = np.maximum(16.0 - limits[0], 0.0) if not vertical else 16.0 - limits[0]
        events = []
        for glyph, src, curves in updates:
            records = [
                stroke_record(stroke, c + offset, i + 1)
                for i, (stroke, c) in enumerate(zip(src.strokes, curves, strict=True))
            ]
            glyph["strokes"] = records
            glyph["origin"] = (np.array(glyph["origin"]) + offset).tolist()
            glyph["phase25_center"] = (
                np.array(glyph["phase25_center"]) + offset
            ).tolist()
            glyph["phase25_bounds"] = bounds(
                cloud([x + offset for x in curves])
            ).tolist()
            guides = []
            samples = [cloud([p + offset], 24) for p in curves]
            for a, b in pairwise(samples):
                distance = cdist(a, b)
                i, j = np.unravel_index(distance.argmin(), distance.shape)
                if 2.4 < distance[i, j] < 32.0:
                    guides.append(
                        {
                            "from": a[i].tolist(),
                            "to": b[j].tolist(),
                            "distance": float(distance[i, j]),
                        }
                    )
            glyph["phase25_internal_gaps"] = guides
            for s in records:
                identity = {
                    "glyph_index": glyph["glyph_index"],
                    "stroke_id": s["stroke_id"],
                }
                events.extend(
                    [
                        {
                            **identity,
                            "action": "move",
                            "pen_state": "up",
                            "position": s["start"],
                        },
                        {
                            **identity,
                            "action": "lower",
                            "pen_state": "down",
                            "position": s["start"],
                        },
                        {**identity, "action": "trace_curve", "pen_state": "down"},
                        {
                            **identity,
                            "action": "lift",
                            "pen_state": "up",
                            "position": s["end"],
                        },
                    ]
                )
        for row in observers:
            row["guide"] = (np.asarray(row["guide"]) + offset).tolist()
        doc["text"] = text
        doc["pen_events"] = events
        doc["coordinate_system"]["size"] = (limits[1] + offset + 20.0).tolist()
        doc["coordinate_system"]["writing_direction"] = direction
        units = {
            k: {
                w: {
                    "weight": v,
                    "source": self.profile(w)["source"],
                    "profile_sha256": self.profile(w)["sha256"],
                    "geometry_model_sha256": self.meta["writers"][w]["phase24_sha256"],
                }
                for w, v in mix.items()
            }
            for k, mix in recipe.items()
        }
        doc["phase25"] = {
            "direction": direction,
            "strength": strength,
            "placement": placement,
            "neatness": neatness,
            "variation": variation,
            "recipe": units,
            "seed": seed,
            "spacing": observers,
            "vertical_source": "horizontal inference" if vertical else None,
            "profile_license": "noncommercial research"
            if any(recipe.values())
            else None,
            "trace_sources": {
                c: self.glyphs[c].source
                for c in dict.fromkeys(visible)
                if c not in self.gen.glyphs
            },
        }
        return doc
