"""Draw with observed component shapes and fit sibling poses in a shared space."""

from functools import lru_cache

import numpy as np

from ..data import digest, read_json
from ..geometry import arc_samples
from ..phase2.data import read_pack
from ..phase23.geometry import polyline
from ..phase24.model import StyleEngine
from ..phase28.graph import load_graph
from ..phase28.inference import ComponentBank, Engine, integrity, recursive, signature
from ..phase28.service import Documents as PreviousDocuments
from ..phase28.tree import info
from . import METHODS, POLICIES, layout
from .parts import Bank

ANCHORS = {"d": 0.0, "e": 0.0, "f": 0.45}


class Control(Engine):
    def __init__(self, gen, model, records, structure):
        self.gen = gen
        self.profile = model["baseline"]
        self.pose = np.asarray(model["legacy_pose"])
        self.styler = StyleEngine(gen)
        self.network = load_graph(model["graph"])
        self.structures = {r["character"]: structure(r["character"]) for r in records}
        self.library = ComponentBank(records, self.structures)
        self.predictions = {}


def fill(points, box, preserve_aspect=False):
    flat = points.reshape(-1, 2)
    span = np.maximum(np.ptp(flat, axis=0), 0.025)
    midpoint = (flat.min(0) + flat.max(0)) / 2
    if preserve_aspect:
        scale = np.ptp(box, axis=0) / span
        # A geometrically flat stroke should be filled along its nonzero axis.
        scale = min(scale[np.ptp(flat, axis=0) >= 0.025], default=0.0)
        return (points - midpoint) * scale + box.mean(0)
    return (points - midpoint) / span * np.ptp(box, axis=0) + box.mean(0)


def isolated_repair(reference, control, candidate):
    """Replace implicated strokes first, using structure and existing stroke geometry."""
    target, combined = signature(reference), signature(candidate)
    current = integrity(target, combined)
    ceiling = integrity(target, signature(control))
    if current <= ceiling:
        return candidate, 0, 1.0
    pair_scores = np.zeros(len(candidate), dtype=int)
    for (a, b), counts in target[0].items():
        if counts != combined[0][a, b] or (target[1][a, b] and not combined[1][a, b]):
            pair_scores[[a, b]] += 1
    result = list(candidate)
    count = 0
    for i in np.argsort(-pair_scores, kind="stable")[:4]:
        if not pair_scores[i]:
            break
        proposed = result.copy()
        proposed[i] = control[i]
        score = integrity(target, signature(proposed))
        if score < current:
            result, current = proposed, score
            count += 1
        if current <= ceiling:
            return result, count, 1.0 - count / len(candidate)
    # Blend only for unresolved global topology and preserve parameter order.
    base = [arc_samples(p, 21) for p in control]
    alternative = [arc_samples(p, 21) for p in result]
    for gain in (0.65, 0.35):
        mixed = [
            polyline(p + gain * (q - p), smooth=True)
            for p, q in zip(base, alternative, strict=True)
        ]
        if integrity(target, signature(mixed)) <= ceiling:
            return mixed, count, gain * (1.0 - count / len(candidate))
    return control, len(candidate), 0.0


def load_model(root):
    model = read_pack(root / "model.json.gz")
    if any(digest(root / f) != checksum for f, checksum in model["sha256"].items()):
        raise ValueError("The fitted sources changed, run phase29 train")
    return model


class Documents(PreviousDocuments):
    phase = "phase29"
    methods = METHODS

    def __init__(self, study):
        gen = study.generator()
        model = load_model(study.out)
        if model["legacy_sha256"] != gen.model_hash:
            raise ValueError("The legacy checkpoint changed, run phase29 train")
        self.configure(study, gen, model)

    def configure(self, study, gen, model):
        self.study, self.gen, self.model = study, gen, model
        self.sha = digest(study.out / "model.json.gz")
        self.population = read_pack(study.out / "fit.json.gz")
        self.support = read_pack(study.out / "support.json.gz")
        self.records = self.population + self.support
        self.trained_characters = frozenset(r["character"] for r in self.population)
        self.budget = len(self.trained_characters)
        items = read_pack(study.out / "components.json.gz")
        self.population_items = items["population"]
        self.support_items = items["support"]
        self.structures = {}
        self.options = (
            read_json(study.out / "selection.json")
            if (study.out / "selection.json").is_file()
            else {}
        )
        self.control = Control(self.gen, self.model, self.population, self.structure)
        self.library = self.control.library
        for row in self.support:
            # Only expose writer IDs here. Separate banks retain the correct adaptation boundary.
            self.library.writer_pose.setdefault(row["writer"], [])
        self.styler = self.control.styler
        self.controls = lru_cache(maxsize=6)(self.controls)
        self.bank = lru_cache(maxsize=6)(self.bank)
        self.glyph = lru_cache(maxsize=3072)(self.glyph)

    def structure(self, char):
        if char not in self.structures:
            self.structures[char] = info(self.gen.glyphs[char])
        return self.structures[char]

    def controls(self, writer):
        eligible = [r for r in self.support if r["writer"] == writer]
        return (
            Control(self.gen, self.model, self.population + eligible, self.structure)
            if eligible
            else self.control
        )

    def bank(self, writer):
        eligible = [r for r in self.support_items if r["writer"] == writer]
        return Bank(self.population_items + eligible)

    def glyph(
        self,
        char,
        method,
        writer=None,
        *,
        anchor=None,
        policy=None,
        trace=False,
        preserve_aspect=False,
    ):
        if method == "auto":
            selected = self.options.get("method", "a")
            paths, note = self.glyph(
                char,
                selected,
                writer,
                anchor=anchor,
                policy=policy,
                trace=trace,
                preserve_aspect=preserve_aspect,
            )
            return paths, {**note, "method": "auto", "selected": selected}
        if method == "g":
            curves, note = self.controls(writer).glyph(char, "e", writer)
            return curves, {**note, "method": "g"}
        base, _ = self.control.glyph(char, "a")
        if writer in self.model["writer_controls"]:
            ref = self.gen.canonical(char)[0]
            personal, _ = self.styler.transform(
                self.model["writer_controls"][writer], char, ref, "geometry", 0.74, 0.0
            )
            base = [
                polyline(
                    0.42 * arc_samples(a, 22) + 0.58 * arc_samples(b, 22), smooth=True
                )
                for a, b in zip(base, personal, strict=True)
            ]
        if method == "a":
            return base, {"method": method, "routes": {}}
        tree = self.structure(char)
        prior_boxes = None
        if method in {"b", "c"}:
            curves, note = self.controls(writer).glyph(char, "d", writer)
            if method == "b":
                return curves, {
                    **note,
                    "method": method,
                    "reference": "phase28_d_matched",
                }
            prior_boxes = np.asarray(note["planned_boxes"])
        descriptor = layout.context(tree)
        anchor = ANCHORS.get(method, 0.0) if anchor is None else anchor
        policy = policy or self.options.get("policy", "example")
        boxes = (
            prior_boxes
            if prior_boxes is not None
            else layout.plan(
                tree,
                descriptor,
                self.model["population"],
                self.model["writer_pose"],
                writer,
                tree["boxes"] if anchor else None,
                anchor,
            )
        )
        if method == "d":
            old = self.controls(writer)
            output, routes = recursive(tree, boxes, base, old.library, writer, "d")
            return output, {
                "method": method,
                "routes": routes,
                "anchor": anchor,
                "planned_boxes": boxes.tolist(),
            }
        bank = self.bank(
            writer
            if writer is not None
            and any(row["writer"] == writer for row in self.support)
            else None
        )
        paths, routes = self.assemble(
            char,
            tree,
            descriptor,
            boxes,
            bank,
            base,
            writer,
            policy,
            trace=trace,
            preserve_aspect=preserve_aspect,
        )
        note = {
            "method": method,
            "routes": routes,
            "policy": policy,
            "anchor": anchor,
            "planned_boxes": boxes.tolist(),
            "fallback_strokes": sum(
                route["route"] == "deformation_fallback" for route in routes.values()
            ),
        }
        if method == "f":
            # Keep the learned proportions during part placement; adjust only unsafe topology.
            fixed, changed, ratio = isolated_repair(
                [s.cubics for s in self.gen.glyphs[char].strokes], base, paths
            )
            note.update({"retained_fraction": ratio, "substituted_strokes": changed})
            if trace:
                note["pre_repair"] = paths
            return fixed, note
        return paths, note

    def assemble(
        self,
        char,
        tree,
        descriptor,
        boxes,
        bank,
        base,
        writer,
        policy,
        *,
        trace=False,
        preserve_aspect=False,
    ):
        nodes, children = tree["nodes"], tree["children"]
        paths, routes = [None] * len(base), {}
        work = [0]
        while work:
            i = work.pop()
            node = nodes[i]
            single_wrapper = i and node.indexes == nodes[node.parent].indexes
            # An exact named donor may cover a whole part, including its inner spacing.
            matched = (
                bank.retrieve(
                    node,
                    descriptor,
                    i,
                    char,
                    writer,
                    policy,
                    similar=all(nodes[j].kind == "stroke" for j in children[i]),
                )
                if i and not single_wrapper
                else None
            )
            if matched:
                points, note = matched
                placed = fill(points, boxes[i], preserve_aspect)
                if trace:
                    note.update({"native_points": points, "placed_points": placed})
                for j, stroke in enumerate(node.indexes):
                    paths[stroke] = polyline(placed[j], smooth=True)
                note["native_aspect"] = float(
                    np.ptp(points[..., 0]) / max(np.ptp(points[..., 1]), 0.004)
                )
                routes[node.key] = note
            elif children[i]:
                work.extend(reversed(children[i]))
                routes[node.key] = {"route": "decompose"}
            else:
                stroke = node.indexes[0]
                paths[stroke] = fill(base[stroke], boxes[i])
                routes[node.key] = {"route": "deformation_fallback"}
        return paths, routes

    def request_settings(self, payload):
        anchor = payload.get("anchor")
        if anchor is not None and (
            type(anchor) not in (int, float) or not 0.0 <= anchor <= 1.0
        ):
            raise ValueError("Reference anchor must be between 0 and 1")
        policy = payload.get("policy")
        if policy is not None and policy not in POLICIES:
            raise ValueError("Unknown component policy")
        return {"anchor": anchor, "policy": policy}

    def donor_page(self, row):
        if row["sample"].startswith("jawild/"):
            page = row["source_page"]
            previous = self.study.previous / "pages" / page
            return (
                previous
                if previous.is_dir()
                else self.study.out / "extra" / "pages" / page
            )
        return super().donor_page(row)
