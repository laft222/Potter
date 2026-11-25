"""Switchable deformation, exemplar, direct trajectory, and hybrid backends."""

from functools import cached_property

import numpy as np

from ..data import digest, read_json
from ..geometry import Stroke, evaluate
from ..phase12.curves import quality_signature, valid_variant
from ..phase12.outputs import stroke_record
from ..phase21.model import Controls, VariationEngine, context
from ..phase23.geometry import polyline
from ..phase24.model import StyleEngine
from ..phase24.service import factor
from ..phase25.common import SMALL, bounds, clean, cloud
from ..phase25.service import Composer, rotate
from ..phase26.service import Exhibition, wrap
from .direct import Direct
from .layout import learn_writer_layout, metrics, observations, place
from .shape import Exemplars, centered
from .training import make_profile

METHODS = {
    "a": "A · 階層変位",
    "b": "B · 原稿の軌跡を優先",
    "c": "C · SDT直接生成",
    "d": "D · 軌跡と変位の併用",
    "auto": "原稿の有無で切り替え",
    "phase26": "Phase 2.6 保存方式",
}


class Workshop:
    def __init__(self, study):
        self.study = study
        path = study.output / "model.json"
        self.model = read_json(path)
        self.sha = digest(path)
        self.paper = read_json(study.output / "teachers.json")
        if self.model["teachers_sha256"] != digest(study.output / "teachers.json"):
            raise ValueError("Phase 2.7 teacher pack has changed; refit the model")
        self.composer = Composer(
            study.studio, study.runs / "phase2.5", study.runs / "phase2.4"
        )
        self.gen = self.composer.gen
        self.controls = StyleEngine(self.gen)
        if self.model["baseline_sha256"] != self.gen.model_hash:
            raise ValueError("The registered source baseline has changed")
        self.scopes = {}

    @cached_property
    def previous(self):
        return Exhibition(self.study.studio, self.study.runs / "phase2.6")

    def scope(self, key):
        if key not in self.scopes:
            self.scopes[key] = self.make_scope(key)
        return self.scopes[key]

    def make_scope(self, key):
        if key in ("strict", "seen"):
            model = self.model["models"][key]
            allowed = {tuple(r) for r in model["support"]}
            data = [
                r
                for w, p in self.paper.items()
                for r in p["records"]
                if (w, r["index"]) in allowed
            ]
            profile = model["deformation"]
            layout = self.model["layout"][key]
        elif key == "tablet":
            data = read_json(self.study.output / "tablet" / "6" / "teachers.json")
            profile = make_profile(
                self.gen, data, [], self.model["seed"], "jawild_2_support"
            )
            layout = learn_writer_layout(
                observations(data, self.gen), self.model["layout"]["strict"]
            )
        else:
            raise ValueError("Unknown evaluation scope")
        return {
            "examples": Exemplars(self.gen, data),
            "support": data,
            "profile": profile,
            "layout": layout,
            "direct": Direct(self.study, self.composer, data, key),
        }

    def baseline(self, char, scope, guard=False):
        if char not in self.gen.glyphs or char in self.gen.punctuation:
            return [p.cubics for p in self.composer.glyphs[char].strokes]
        base = self.gen.canonical(char)[0]
        value, _ = self.controls.transform(
            scope["profile"], char, base, "geometry", 1.0, float(guard)
        )
        return value

    def glyph(self, char, method, scope, guard=False, raw=None, sample=None):
        tag = {"method": method}
        if method == "auto":
            instances = scope["examples"].by_char.get(char, ())
            source_writers = {r["writer"] for r in instances}
            selected = "b" if len(source_writers) >= 3 else "a"
            shape, info = self.glyph(char, selected, scope, guard)
            return shape, {**info, "method": "auto", "selected_backend": selected}
        if char not in self.gen.glyphs or char in self.gen.punctuation:
            return self.baseline(char, scope), {**tag, "route": "reference_symbol"}
        if method == "a":
            return self.baseline(char, scope, guard), {
                **tag,
                "route": "estimated_deformation",
            }
        if method == "c":
            if not raw or not raw["curves"]:
                return self.baseline(char, scope, guard), {
                    **tag,
                    "route": "empty_sdt_fallback",
                }
            return [np.asarray(c) for c in raw["curves"]], {
                **tag,
                "route": "direct_trajectory",
                "sdt": raw["adaptation"],
                "tokens": raw["tokens"],
            }
        lib = scope["examples"]
        if method == "d":
            paths, info = lib.hybrid(char, self.baseline(char, scope, False))
        else:
            paths, info = lib.predict(char, sample)
        if guard:
            ref = self.baseline(char, scope, True)
            if not valid_variant(quality_signature(ref), quality_signature(paths)):
                # Optional classic look; the fidelity condition leaves these differences in place.
                return ref, {**tag, **info, "route": "guard_fallback"}
        return paths, {**tag, **info}

    def render(self, payload):
        mode = payload.get("method", "auto")
        if mode not in METHODS:
            raise ValueError("Unknown Phase 2.7 backend")
        seed = payload.get("seed", self.model["seed"])
        raw_text = payload.get("text", "")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Choose a seed from 0 to 4294967295")
        if not isinstance(raw_text, str) or len(raw_text) > 220:
            raise TypeError("Input must have 1 to 220 characters")
        text = clean(raw_text)
        direction = payload.get("direction", "horizontal")
        if direction not in ("horizontal", "vertical"):
            raise ValueError("Unknown writing direction")
        cols = payload.get("columns", 16 if direction == "vertical" else 24)
        if type(cols) is not int or not 1 <= cols <= 40:
            raise ValueError("Columns must be 1 to 40")
        variation = factor(payload.get("variation", 0.0), 3.0)
        guard = payload.get("guard", False)
        if not isinstance(guard, bool):
            raise TypeError("Structure correction must be enabled or disabled")
        if mode == "phase26":
            return self.previous.render(
                {
                    "text": text,
                    "seed": seed,
                    "variation": variation,
                    "direction": direction,
                    "columns": cols,
                },
                preset=payload.get("preset", "letter"),
            )
        scope_key = payload.get("scope", "seen")
        # JaWildText support remains an evaluation-only in-context task.
        scope = self.scope(scope_key)
        sheet = wrap(text, cols) if payload.get("reflow", True) else text
        entries = sequence(sheet, cols)
        chars = {c for c, _, _ in entries}
        if not entries or chars - self.composer.glyphs.keys():
            raise ValueError(
                "Unsupported characters: "
                + "".join(sorted(chars - self.composer.glyphs.keys()))
            )
        infer = [
            c for c in chars if c in self.gen.glyphs and c not in self.gen.punctuation
        ]
        direct = scope["direct"].generate(infer) if mode == "c" and infer else {}
        values = []
        routes = []
        for i, (c, line, col) in enumerate(entries):
            native, info = self.glyph(
                c,
                mode,
                scope,
                guard,
                direct.get(c),
                [seed, i] if payload.get("sample_exemplars") and mode == "b" else None,
            )
            paths = centered(native)
            if direction == "vertical":
                if c in "ー「」『』()":
                    paths = [rotate(p) for p in paths]
                if c in "、。" or c in SMALL:
                    info["vertical_sidebearing"] = True
            values.append(paths)
            routes.append(info)
        if variation:
            values = self.vary(values, entries, seed, variation)
        if payload.get("layout", True):
            shape = {
                c: metrics([s.cubics for s in self.composer.glyphs[c].strokes])
                for c in chars
            }
            curves, spacing = place(
                values, entries, shape, scope["layout"], seed, variation, direction
            )
            if direction == "vertical":
                curves = [
                    [p + [17.0, 0] for p in a] if r.get("vertical_sidebearing") else a
                    for a, r in zip(curves, routes, strict=True)
                ]
        else:
            curves = grid(values, entries, direction)
            spacing = []
        return self.document(
            text,
            entries,
            curves,
            routes,
            seed,
            direction,
            {
                "method": mode,
                "scope": scope_key,
                "guard": guard,
                "variation": variation,
                "layout": "learned_scan"
                if payload.get("layout", True)
                else "normalization_grid",
                "spacing": spacing,
                "model_sha256": self.sha,
                "license": "Apache-2.0 support, CC BY-NC 4.0 pooled research"
                if scope_key == "tablet"
                else "CC BY-NC 4.0 research",
            },
        )

    def vary(self, values, entries, seed, amount):
        # Reuse the Phase 2.1 contextual modes. Variable-pen-count trajectories get the shared affine only.
        model = VariationEngine(self.gen, Controls(variation=amount))
        rows = [{"character": c, "line": l, "column": n} for c, l, n in entries]
        state = tuple(
            tuple(x) for x in context(rows, seed, 1, model.controls.correlation)
        )
        result = []
        for i, ((c, _, _), curves) in enumerate(zip(entries, values, strict=True)):
            if c not in self.gen.glyphs or c in self.gen.punctuation:
                result.append(curves)
                continue
            delta, factors, _, _, matrix = model.field(c, seed, 1, i, state)
            center = bounds(cloud(curves, 22)).mean(0)
            level = amount / 3.0
            affine = [p + (p - center) @ (level * matrix) for p in curves]
            guess = affine
            if len(delta) == len(curves):
                t = np.linspace(0, 1, 36)
                trial = [
                    polyline(evaluate(p, t) + level * f * evaluate(d, t), smooth=True)
                    for p, d, f in zip(affine, delta, factors, strict=True)
                ]
                if valid_variant(quality_signature(affine), quality_signature(trial)):
                    guess = trial
            result.append(guess)
        return result

    def document(
        self, text, entries, curves, routes, seed, direction, notes, *, keep_page=False
    ):
        box = bounds(cloud([p for piece in curves for p in piece], 24))
        offset = np.zeros(2) if keep_page else 16.0 - box[0]
        size = (box[1] + offset + 20.0).tolist()
        glyphs = []
        events = []
        components = {}
        for index, ((char, line, col), shape, info) in enumerate(
            zip(entries, curves, routes, strict=True)
        ):
            template = self.composer.glyphs[char]
            if info.get("route") == "direct_trajectory" or len(shape) != len(
                template.strokes
            ):
                ids = [
                    Stroke(f"direct-{i + 1}", None, (), p) for i, p in enumerate(shape)
                ]
            else:
                ids = template.strokes
            if char in self.gen.glyphs and info.get("route") != "direct_trajectory":
                components[char] = [
                    {"element": el, "position": pos, "stroke_indexes": list(i)}
                    for el, pos, i in self.gen.features(char)["parts"]
                ]
            strokes = [
                stroke_record(s, p + offset, i + 1)
                for i, (s, p) in enumerate(zip(ids, shape, strict=True))
            ]
            for s in strokes:
                core = {"glyph_index": index, "stroke_id": s["stroke_id"]}
                events.extend(
                    [
                        {
                            **core,
                            "action": "move",
                            "pen_state": "up",
                            "position": s["start"],
                        },
                        {
                            **core,
                            "action": "lower",
                            "pen_state": "down",
                            "position": s["start"],
                        },
                        {**core, "action": "trace_curve", "pen_state": "down"},
                        {
                            **core,
                            "action": "lift",
                            "pen_state": "up",
                            "position": s["end"],
                        },
                    ]
                )
            glyphs.append(
                {
                    "character": char,
                    "glyph_index": index,
                    "line": line,
                    "column": col,
                    "origin": (bounds(cloud(shape, 18)).mean(0) + offset).tolist(),
                    "training_status": info.get("route", "unknown"),
                    "phase27": info,
                    "strokes": strokes,
                }
            )
        return {
            "kind": "mixed-script-stroke-document",
            "schema_version": 1,
            "coordinate_system": {
                "size": size,
                "cell": 109,
                "writing_direction": direction,
            },
            "text": text,
            "seed": seed,
            "variant": int(bool(notes.get("variation"))),
            "source": self.gen.model["source"],
            "model_sha256": self.sha,
            "glyphs": glyphs,
            "component_groups": components,
            "phase27": notes,
            "pen_events": events,
        }


def sequence(text, cols):
    entries = []
    line, col = 0, 0
    for c in text:
        if c == "\n":
            line += 1
            col = 0
            continue
        if col >= cols:
            line += 1
            col = 0
        if c not in " 　":
            entries.append((c, line, col))
        col += 1
    return entries


def grid(paths, entries, direction="horizontal"):
    out = []
    for value, (_, line, col) in zip(paths, entries, strict=True):
        origin = np.array(
            [col * 106.0, line * 125.0]
            if direction == "horizontal"
            else [-line * 125.0, col * 106.0]
        )
        out.append([p + origin for p in value])
    return out
