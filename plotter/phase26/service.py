"""Optional refinements, exhibited presets and ordered writing documents."""

from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist

from ..data import digest, read_json
from ..phase25.common import SMALL, bounds, category, clean, cloud, variant_of
from ..phase25.experiment import presets as phase25_presets
from ..phase25.layout import optical_distance, spacing_measurement
from ..phase25.marks import apply_marks, separate_marks
from ..phase25.service import GROUPS, Composer
from .geometry import repair_glyph
from .training import gap_kind

OPENING = frozenset("「『(")
CLOSING = frozenset("、。！？!?・：:」』)ー") | SMALL
GAP_RUNNING = frozenset(("latin", "digit"))


def wrap(text, columns):
    if type(columns) is not int or not 1 <= columns <= 40:
        raise ValueError("行の字数は1〜40字で指定してください")
    if columns == 1:
        return text
    lines = []
    for paragraph in text.split("\n"):
        while len(paragraph) > columns:

            def allowed(part, cut):
                a, b = part[cut - 1 : cut + 1]
                return (
                    b not in CLOSING
                    and a not in OPENING
                    and not all(category(c) in GAP_RUNNING for c in (a, b))
                )

            candidates = [
                i
                for i in range(max(2, columns - 10, int(columns * 0.6)), columns + 1)
                if allowed(paragraph, i)
            ]
            ends = "、。！？!?・"
            natural = [
                i
                for i in candidates
                if paragraph[i - 1].isspace() or paragraph[i - 1] in ends
            ]
            script_boundary = [
                i
                for i in candidates
                if category(paragraph[i - 1]) == "hiragana"
                and category(paragraph[i]) == "kanji"
                and i >= columns - 6
            ]
            target = natural or script_boundary or candidates
            cut = (
                target[-1]
                if target
                else next(
                    (i for i in range(columns, 1, -1) if allowed(paragraph, i)), columns
                )
            )
            lines.append(paragraph[:cut])
            paragraph = paragraph[cut:]
        lines.append(paragraph)
    result = "\n".join(lines)
    return result if len(result) <= 220 else text


def stroke_arrays(glyph):
    return [np.asarray(r["curve_parameters"]["segments"]) for r in glyph["strokes"]]


class Profiles(Composer):
    def __init__(self, studio, previous, previous24, output, entries):
        super().__init__(studio, previous, previous24)
        self.original = tuple(self.meta["writers"])
        self.new = Path(output)
        self.entries = entries
        self.meta["writers"].update(
            {
                w: {"phase24_sha256": src["profile_sha256"]}
                for w, src in self.entries.items()
            }
        )

    def profile(self, key):
        if key not in self.entries:
            return super().profile(key)
        if key not in self.profiles:
            path = self.new / "profiles" / f"{key}.json"
            expected = self.entries[key]["profile_sha256"]
            if digest(path) != expected:
                raise ValueError("Phase 2.6 writer profile hash mismatch")
            self.profiles[key] = {**read_json(path), "sha256": expected}
        return self.profiles[key]


class Exhibition:
    def __init__(self, studio, output, previous25=None, previous24=None):
        self.studio = studio
        self.output = Path(output)
        path = self.output / "model.json"
        self.model = read_json(path)
        self.sha = digest(path)
        self.composer = Profiles(
            studio,
            previous25 or self.output.parent / "phase2.5",
            previous24 or self.output.parent / "phase2.4",
            self.output,
            self.model["profiles"],
        )
        self.gen = self.composer.gen
        if self.gen.model_hash != self.model["baseline_sha256"]:
            raise ValueError(
                "The Phase 2.6 model requires its original Phase 2 baseline"
            )

    def presets(self):
        old = phase25_presets(self.composer.original)["combined"]
        people = self.model["profiles"]
        fluid = max(people, key=lambda k: (people[k]["observed_curved_arc_ratio"], k))
        linear = min(
            (w for w in people if w != fluid),
            key=lambda k: (people[k]["observed_straight_arc_ratio"], k),
        )
        daily = max(people, key=lambda k: len(people[k]["characters"]))

        def mix(w):
            return {g: {w: 1.0} for g in GROUPS}

        # Reference-normalized ink curve estimates choose the two contrasting sources.
        return {
            "classic": {
                "label": "整った基準",
                "recipe": {},
                "strength": 0.0,
                "neatness": 1.0,
            },
            "letter": {
                "label": "丁寧な手紙",
                "recipe": old,
                "strength": 0.80,
                "neatness": 1.0,
            },
            "daily": {
                "label": "日常のボールペン字",
                "recipe": mix(daily),
                "strength": 1.0,
                "neatness": 0.85,
            },
            "fluid": {
                "label": f"曲線の動きが大きい見本 {fluid[-3:]}",
                "recipe": mix(fluid),
                "strength": 1.0,
                "neatness": 0.9,
            },
            "angular": {
                "label": f"まっすぐな筆画が多い見本 {linear[-3:]}",
                "recipe": mix(linear),
                "strength": 1.0,
                "neatness": 0.85,
            },
            "faithful": {
                "label": f"見本に忠実 {daily[-3:]}",
                "recipe": mix(daily),
                "strength": 1.0,
                "neatness": 0.0,
            },
        }

    def render(self, payload, mode="refined", preset="letter", *, details=False):
        if mode not in {"legacy", "refined"}:
            raise ValueError("Unknown Phase 2.6 generation method")
        supplied = preset if isinstance(preset, dict) else self.presets()[preset]
        request = {**supplied, **payload}
        request.pop("label", None)
        direction = request.get("direction", "horizontal")
        columns = request.get("columns", 16 if direction == "vertical" else 24)
        request["columns"] = columns
        original = request.get("text", "")
        if not isinstance(original, str):
            raise TypeError("Text must be a string")
        text = clean(original)
        enabled = mode == "refined" and request.get("strength", 1.0) != 0.0
        request["text"] = (
            wrap(text, columns)
            if enabled
            and request.get("reflow", True)
            and float(request.get("placement", 1.0))
            else text
        )
        start = perf_counter()
        doc = self.composer.render(request)
        if enabled:
            self.refine(doc, request, text)
        timing = perf_counter() - start
        if details:
            return doc, timing
        return doc

    def refine(self, doc, request, text):
        direction = request.get("direction", "horizontal")
        axis = int(direction == "vertical")
        guard = float(request.get("neatness", 1.0))
        influence = min(1.0, float(request["strength"]))
        placement = influence * float(request.get("placement", 1.0))
        # Source fidelity mode can retain observed bends; curve protection is independent of the seed.
        force = influence * guard
        shifted = 0.0
        last = None
        placed = []
        shape = {"repaired_strokes": 0, "rejected_strokes": 0, "mark_priors": 0}
        gaps = []
        mark_count = 0
        recipe = self.composer.weights(request.get("recipe", {}))
        latin_controls, latin_weight = self.composer._average(
            recipe, "whole", lambda p: p["learned"]["mean_geometry"]["global"]
        )
        reading = {g["line"]: {} for g in doc["glyphs"]}
        for g in doc["glyphs"]:
            reading[g["line"]][g["column"]] = g["character"]
        for glyph in doc["glyphs"]:
            letter = glyph["character"]
            ref = [s.cubics for s in self.composer.glyphs[letter].strokes]
            paths = stroke_arrays(glyph)
            split = variant_of(letter, self.composer.glyphs)
            rule = self.model["seams"].get(category(letter), {"threshold_deg": 8.0})
            if force and category(letter) not in ("punct", "latin", "digit"):
                paths, changed, rejected = repair_glyph(
                    paths,
                    ref,
                    rule["threshold_deg"],
                    force,
                    split[2] if split else None,
                )
                shape["repaired_strokes"] += changed
                shape["rejected_strokes"] += rejected
            if guard and latin_controls is not None and category(letter) in GAP_RUNNING:
                # Transfer only low-amplitude affine balance from the selected writer estimates.
                _, _, sx, sy, skew_x, skew_y = latin_controls
                matrix = np.eye(2) + force * latin_weight * 0.40 * np.clip(
                    np.array([[sx, skew_y], [skew_x, sy]]) / 109.0, -0.12, 0.12
                )
                center = bounds(cloud(paths)).mean(0)
                paths = [(c - center) @ matrix + center for c in paths]
            if split and force:
                mark_count += 1
                paths, used = self.marks(paths, ref, split, force)
                shape["mark_priors"] += used
            pts = cloud(paths, 32)
            if last and last[0]["line"] == glyph["line"]:
                prev, other = last
                blank = max(0, glyph["column"] - prev["column"] - 1)
                move = 0.0
                original = pts.copy()
                pts[:, axis] += shifted
                optical, tight, shared = optical_distance(other, pts, axis)
                if placement:
                    relative = (
                        self.model["gaps"]
                        .get(gap_kind(prev["character"], letter), {})
                        .get("relative", 0.0)
                    )
                    target = optical + relative

                    def ascii_member(ch, col, line=reading[glyph["line"]]):
                        if category(ch) in GAP_RUNNING:
                            return True
                        return ch in ":/.-" and all(
                            category(line.get(k, "")) in GAP_RUNNING
                            for k in (col - 1, col + 1)
                        )

                    tight_run = (
                        not blank
                        and ascii_member(prev["character"], prev["column"])
                        and ascii_member(letter, glyph["column"])
                    )
                    if tight_run:
                        target = min(target, 16.0)

                    if blank:
                        target = max(target, 18.0 + 16.0 * blank)
                    move = np.clip((target - optical) * placement, -36.0, 14.0)
                    if shared:
                        move = max(move, (5.2 if tight_run else 3.4) - tight)
                shifted += move
                pts = original
            else:
                shifted = 0.0
            delta = np.zeros(2)
            delta[axis] = shifted
            curves = [c + delta for c in paths]
            points = pts + delta
            origin = np.asarray(glyph["origin"]) + delta
            placed.append((glyph, curves, points, origin))
            if last and last[0]["line"] == glyph["line"]:
                p, q, n, guide = spacing_measurement(last[1], points, axis)
                gaps.append(
                    {
                        "left": last[0]["glyph_index"],
                        "right": glyph["glyph_index"],
                        "optical_gap": p,
                        "tightest_gap": q,
                        "shared_strips": n,
                        "guide": guide,
                    }
                )
            last = (glyph, points)
        refresh(doc, placed, axis, gaps)
        doc["text"] = text
        doc["phase26"] = {
            "direction": direction,
            "processed_text": request["text"],
            "model_sha256": self.sha,
            "baseline": "phase2.5",
            "geometry": {**shape, "marked_glyphs": mark_count},
            "license_scope": self.model["license_scope"],
            "request": {
                k: request[k]
                for k in (
                    "seed",
                    "columns",
                    "strength",
                    "neatness",
                    "recipe",
                    "placement",
                    "variation",
                )
                if k in request
            },
        }
        return doc

    def marks(self, paths, ref, split, force):
        fit = self.model["marks"][split[1]]
        start = split[2]
        # An additional writer-pooled prior can nudge a well-separated mark, but not replace it.
        if not fit["count"]:
            return separate_marks(paths, split), False
        want = apply_marks(paths, ref, split, np.asarray(fit["delta"]), 0.45, False)
        gain = min(0.30, fit["count"] / (fit["count"] + 14) * 0.5) * force
        candidates = paths[:start] + [
            a + (b - a) * gain
            if a.shape == b.shape
            else a + (cloud([b]).mean(0) - cloud([a]).mean(0)) * gain
            for a, b in zip(paths[start:], want[start:], strict=True)
        ]
        # Original shape and endpoint ordering are the fallback if a change hurts separation.
        old = cdist(cloud(paths[:start]), cloud(paths[start:])).min()
        new = cdist(cloud(candidates[:start]), cloud(candidates[start:])).min()
        if new < min(old - 0.5, 3.45):
            return separate_marks(paths, split), False
        return separate_marks(candidates, split, paths[start:]), True


def refresh(doc, placed, axis, gaps):
    total = bounds(np.concatenate([r[2] for r in placed]))
    offset = np.maximum(15.0 - total[0], 0.0)
    events = {}
    for glyph, path, points, origin in placed:
        glyph["origin"] = (origin + offset).tolist()
        glyph["phase25_bounds"] = bounds(points + offset).tolist()
        glyph["phase25_center"] = bounds(points + offset).mean(0).tolist()
        glyph["phase25_internal_gaps"] = []
        for stroke, c in zip(glyph["strokes"], path, strict=True):
            arr = c + offset
            stroke["curve_parameters"]["segments"] = arr.tolist()
            stroke["start"], stroke["end"] = arr[0, 0].tolist(), arr[-1, -1].tolist()
            events[(glyph["glyph_index"], stroke["stroke_id"])] = stroke
    for row in doc["pen_events"]:
        stroke = events.get((row["glyph_index"], row["stroke_id"]))
        if stroke is not None and "position" in row:
            row["position"] = stroke["end" if row["action"] == "lift" else "start"]
    old = np.asarray(doc["coordinate_system"]["size"])
    size = total[1] + offset + 20.0
    size[1 - axis] = max(size[1 - axis], old[1 - axis])
    doc["coordinate_system"]["size"] = size.tolist()
    if "phase25" in doc:
        for gap in gaps:
            gap["guide"] = (np.array(gap["guide"]) + offset).tolist()
        doc["phase25"]["spacing"] = gaps
