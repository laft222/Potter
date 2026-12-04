"""Combine existing displacement, component, and optical layout without replacing Studio."""

from functools import lru_cache
from importlib.util import find_spec

import numpy as np

from ..data import digest
from ..geometry import arc_samples
from ..phase2.data import read_pack
from ..phase2.model import predict
from ..phase2.structure import FeatureStore
from ..phase12.curves import quality_signature, valid_variant, warp_glyph
from ..phase23.geometry import polyline
from ..phase24.model import StyleEngine
from ..phase25.common import variant_of
from ..phase25.marks import apply_marks, separate_marks
from ..phase25.shape import Mixer, SHAPE_GROUPS, decompose
from ..phase28.tree import info, maps, shape_boxes
from ..phase29 import layout, parts
from ..phase29.assets import load_model
from ..phase103 import OBJECTIVES
from ..phase103.adaptation import mark_delta, mark_profiles, robust_rows
from ..studio.layout import Phase312, separated
from .profiles import normalize_profile

from . import KNOBS, MODES, SELECTORS

EMPTY_POSE = {"all": {}, "parts": {}}


class Glyphs:
    def __init__(self, reference):
        self.reference = reference
        self.read = lru_cache(maxsize=4096)(reference.read)

    def __contains__(self, char):
        return self.reference.has(char)

    def __getitem__(self, char):
        return self.read(char)


class Phase102(Phase312):
    version = "phase10.2-studio/1"

    def __init__(self, reference, root, cfg):
        super().__init__(reference)
        self.glyphs = Glyphs(reference)
        self.features = FeatureStore(self.glyphs)
        self.punctuation = "、。「」『』・！？.,!?ー"
        self.styler = StyleEngine(self)
        self.mixer = Mixer(self.styler)
        self.tree = lru_cache(maxsize=2048)(lambda c: info(self.glyphs[c]))
        self.canonical = lru_cache(maxsize=2048)(self.canonical)
        self.hierarchy_fields = lru_cache(maxsize=2048)(self.hierarchy_fields)
        self.asset_paths = {
            "hierarchy": root / cfg["hierarchy"],
            "parts": root / cfg["parts"],
            "ocr": root / cfg["ocr"],
        }
        self.model_hash = (digest(self.asset_paths["hierarchy"])
                           if self.asset_paths["hierarchy"].is_file() else reference.source["archive_sha256"])
        self.sources = [self.provenance]
        self.asset_ids = {"hierarchy": self.model_hash}
        self.model = None
        if self.asset_paths["hierarchy"].is_file():
            checkpoint = read_pack(self.asset_paths["hierarchy"])
            if checkpoint["kind"] != "phase102-hierarchy" or checkpoint["source"] != reference.source:
                raise ValueError("階層変位のチェックポイントが基準字形と一致しません。")
            self.model = checkpoint
            self.sources.append(checkpoint["teacher"] | {"checkpoint_sha256": self.model_hash})
        self.shared = lru_cache(maxsize=1)(self.shared)
        home = self.asset_paths["parts"]
        if all((home / f"{asset}.json.gz").is_file() for asset in ("model", "components", "support", "fit")):
            self.asset_ids["parts"] = digest(home / "model.json.gz")
        self.ocr = self.asset_paths["ocr"]

    def capabilities(self):
        return {
            "hierarchy": self.model is not None,
            "parts": "parts" in self.asset_ids,
            "ocr": (self.ocr / "src/ocr.py").is_file()
            and any((self.ocr / "src/model").glob("*.onnx"))
            and all(find_spec(name) is not None for name in ("onnxruntime", "cv2", "tqdm")),
            "methods": MODES,
            "objectives": OBJECTIVES,
        }

    def canonical(self, char):
        glyph = self.glyphs[char]
        ref = [s.cubics for s in glyph.strokes]
        if self.model is None or not "\u3400" <= char <= "\u9fff":
            return ref, False
        g, local = predict(self.model, self.features(char), "hierarchical")
        return warp_glyph(glyph, g, local), True

    def hierarchy_fields(self, char):
        if self.model is None or not "\u3400" <= char <= "\u9fff":
            return None
        glyph = self.glyphs[char]
        block = self.features(char)
        g, local = predict(self.model, block, "hierarchical")
        return decompose(g, local, glyph, block["parts"])

    def shared(self):
        if "parts" not in self.asset_ids:
            return None
        home = self.asset_paths["parts"]
        model = load_model(home)
        data = read_pack(home / "components.json.gz")["population"]
        return model["population"], parts.Bank(data)

    def profile(self, raw, *, allow_partial=False):
        result = normalize_profile(raw, self.glyphs, allow_partial=allow_partial)
        if result["source"]["reference_sha256"] != self.reference.source["archive_sha256"]:
            raise ValueError("筆跡プロフィールの基準字形が一致しません。")
        return result

    def fit_profile(self, raw, *, robust=False):
        label = raw["source"]["image_sha256"]
        rows = [{
            **row, "page": row.get("document", 0), "box": [], "original_polygon": [],
            "sample": f"{label[:12]}/{i}", "writer": label, "license": raw["source"]["license"],
            "source_page": label if "documents" not in raw else raw["documents"][row["document"]]["image_sha256"],
            "image_curves": warp_glyph(self.glyphs[row["character"]], row["global"], row["local"]),
        } for i, row in enumerate(raw["samples"])]
        if robust:
            rows = robust_rows(rows)
        fitted = self.styler.train(rows, [], raw["source"], include_native=False)
        observed = list(parts.observations(rows, self))
        pose = layout.fit(observed)
        return {"label": label, "fitted": fitted, "pose": pose, "bank": parts.Bank(observed),
                "gap": raw["gap"], "seen": set(fitted["trained_characters"]),
                "marks": mark_profiles(rows, self.glyphs) if robust else {}}

    def structure(self, char):
        return self.tree(char)

    def shape_line(self, line, settings, edited, offset, check):
        profiles = settings.get("_writer_models", ())
        shape_profile, space_profile = [
            profiles[min(int(settings[key]), len(profiles) - 1)] if profiles else None
            for key in ("legacy_shape_writer", "legacy_space_writer")
        ]
        rules = settings.get("_writer_rules", {})
        for slot in super().shape_line(line, settings, edited, offset, check):
            check()
            if slot["source"] in {"unsupported", "edited"} or slot["alt"] != "hand":
                yield slot
                continue
            char = slot["character"]
            rule = rules.get(char, {})
            mode = rule.get("method", settings["legacy_method"])
            if char not in self.glyphs or char in self.punctuation:
                yield slot
                continue
            yield self.styled(slot, settings, mode, rule.get("parts", {}), shape_profile, space_profile)

    def styled(self, slot, settings, mode, overrides, shape_profile, space_profile):
        char = slot["character"]
        glyph = self.glyphs[char]
        tree = self.tree(char)
        authored = [np.asarray(s["cubics"]) for s in slot["strokes"]]
        ref = [s.cubics for s in glyph.strokes]
        compatible = len(authored) == len(ref)
        tag = variant_of(char, self.glyphs)
        route = {"engine": "phase10.2", "mode": mode, "coverage": {},
                 "writer_seen": bool(shape_profile and char in shape_profile["seen"])}
        objective = settings.get("legacy_objective", "legacy")
        if objective != "legacy":
            route["objective"] = objective
        route["components"] = {n.key: n.element for n in tree["nodes"] if n.kind == "component" and n.element}
        if not compatible:
            return slot | {"source_study": route | {"fallback": "authored-stroke-count"}}
        if mode == "baseline" and not overrides:
            return slot | {"source_study": route}
        stroke, pose, inner, guard, _ = (settings[key] for key in KNOBS)
        hierarchy = authored
        fields = self.hierarchy_fields(char)
        scales = {"whole": pose, "stroke": stroke, "component": pose, "space": inner}
        if objective == "polished":
            scales = {name: value * 0.45 for name, value in scales.items()}
        if fields is not None:
            hierarchy, _ = self.mixer.apply(
                authored, char, {key: [(fields, ratio)] for key, ratio in scales.items()}, 1.0, 0,
            )
        elif "\u3400" <= char <= "\u9fff" and mode != "baseline":
            route["fallback"] = "hierarchy-missing"
        transfer = hierarchy
        if shape_profile or space_profile:
            main = self.mixer.fields(shape_profile["fitted"], char) if shape_profile else None
            spacing = self.mixer.fields(space_profile["fitted"], char) if space_profile else None
            grouped = {
                group: [(source, scales[group])] if source is not None else []
                for group in SHAPE_GROUPS
                for source in [spacing if group in {"space", "component"} else main]
            }
            transfer, amount = self.mixer.apply(hierarchy, char, grouped, 1.0, 0 if objective == "personal" else guard)
            route["transfer_gain"] = amount
        variants = {"baseline": authored, "hierarchical": hierarchy, "transfer": transfer}
        wanted = {mode, *overrides.values()}
        for name in ("parts", "hybrid"):
            if name not in wanted and not (name == "hybrid" and "hybrid-selective" in wanted):
                continue
            base = transfer if name == "hybrid" else hierarchy
            paths, coverage, corrections = self.combine_parts(
                char, tree, base, shape_profile, space_profile,
                scales["stroke"], scales["component"], scales["space"], tag,
            )
            variants[name] = paths
            route["coverage"][name] = coverage
            if name == mode:
                route["fitted_strokes"] = corrections
                if (stroke or pose) and not (shape_profile or space_profile or self.shared()):
                    route["fallback"] = "no-parts-data"
        if "hybrid-selective" in wanted:
            variants["hybrid-selective"] = variants["hybrid"]
        if (shape_profile or space_profile) and wanted & {"transfer", "hybrid", "parts", "hybrid-selective"}:
            route["personal_sources"] = {
                name: profile["label"] for name, profile in (("shape", shape_profile), ("space", space_profile)) if profile
            }
        if mode == "transfer" and not (shape_profile or space_profile):
            route["fallback"] = "no-personal-profile"
        proposed = list(variants[mode])
        for node in tree["nodes"]:
            if node.key in overrides:
                for idx in node.indexes:
                    proposed[idx] = variants[overrides[node.key]][idx]
        amount = 1.0
        if guard:
            signature = quality_signature(authored)
            if not valid_variant(signature, quality_signature(proposed)):
                if objective == "personal" and mode in {"transfer", "hybrid", "hybrid-selective"} and not overrides:
                    safe, safe_gain = guarded_mix(authored, proposed, signature, guard)
                    proposed, accepted = replace_by_part(tree, safe, proposed, signature, guard)
                    amount = max(safe_gain, accepted / len(authored))
                    route["selective_strokes"] = accepted
                elif mode == "hybrid-selective" and not overrides:
                    safe_transfer, _ = guarded_mix(authored, transfer, signature, guard)
                    proposed, accepted = replace_by_part(tree, safe_transfer, proposed, signature, guard)
                    amount = accepted / len(authored)
                    route["selective_strokes"] = accepted
                else:
                    proposed, amount = guarded_mix(authored, proposed, signature, guard)
        if tag and (mode != "baseline" or overrides):
            count = tag[2]
            delta = mark_delta(shape_profile, char, tag[1]) if objective == "personal" else None
            if objective != "legacy" and delta is None and marks_clear(proposed, count) and mark_topology(authored, proposed, count):
                marked = proposed
            else:
                marked = apply_marks(proposed, ref, tag, delta, stroke if delta is not None else 0, False)
            safe = separate_marks(marked, tag, proposed[count:])
            if marks_clear(safe, count) and mark_topology(authored if objective != "legacy" else proposed, safe, count):
                proposed = safe
                route["marks"] = tag[1]
                if objective != "legacy":
                    route["mark_source"] = "writer" if delta is not None else "retained-or-repaired"
            else:
                route["marks"] = "unchanged-guard"
        route["retained"] = round(amount, 3)
        if not amount:
            retains_transfer = objective != "personal" and "selective_strokes" in route
            route["fallback"] = "selective-transfer" if retains_transfer else "topology-guard"
        strokes, split = separated([
            {**row, "cubics": c.round(5).tolist()} for row, c in zip(slot["strokes"], proposed, strict=True)
        ])
        return slot | {"strokes": strokes, "source_split": slot["source_split"] or split, "source_study": route}

    def combine_parts(self, char, tree, base, shape_profile, space_profile, stroke, pose, inner, tag):
        shared = None if (shape_profile and space_profile) or not (stroke or pose) else self.shared()
        source = space_profile["pose"] if space_profile else shared[0] if shared else None
        nodes = tree["nodes"]
        desc = layout.context(tree)
        boxes = shape_boxes(nodes, [arc_samples(p, 25) for p in base])
        target = boxes
        if source and pose:
            planned = layout.plan(tree, desc, source, EMPTY_POSE, None, boxes * 1.09, anchor=0.55) / 1.09
            target = boxes + (planned - boxes) * pose
        bank = shape_profile["bank"] if shape_profile else shared[1] if shared else None
        counts = {"component": 0, "stroke_pattern": 0, "deformation": 0}
        paths = list(base)
        applied = 0
        pending = list(reversed(tree["children"][0]))
        while pending:
            i = pending.pop()
            node = nodes[i]
            if tag and any(index >= tag[2] for index in node.indexes):
                pending.extend(reversed(tree["children"][i]))
                continue
            match = bank.retrieve(node, desc, i, char, shape_profile["label"] if shape_profile else None,
                                  "example", similar=node.kind == "stroke") if bank and stroke else None
            if match:
                points, note = match
                placed = parts.fill(points, target[i], preserve_aspect=True)
                for j, p in zip(node.indexes, placed, strict=True):
                    moved = maps([base[j]], boxes[i], target[i])[0] if pose and source else base[j]
                    candidate = polyline(p, smooth=True)
                    # Center-to-center translation controls internal white space independently.
                    offset = arc_samples(moved, 13).mean(0) - p.mean(0)
                    paths[j] = blend([moved], [candidate + (1 - inner) * offset], stroke)[0]
                counts[note["route"]] += len(node.indexes)
                applied += len(node.indexes)
            elif tree["children"][i]:
                pending.extend(reversed(tree["children"][i]))
            else:
                j = node.indexes[0]
                if source and pose:
                    paths[j] = maps([base[j]], boxes[i], target[i])[0]
                counts["deformation"] += 1
        return paths, counts, applied


def guarded_mix(authored, proposal, signature, guard):
    for amount in (1.0, 1 - 0.55 * guard, 1 - 0.85 * guard):
        candidate = blend(authored, proposal, amount)
        if valid_variant(signature, quality_signature(candidate)):
            return candidate, amount
    return authored, 0.0


def replace_by_part(tree, safe, proposal, signature, guard):
    nodes = tree["nodes"]
    children = tree["children"]
    pending = list(reversed(children[0]))
    output, count = list(safe), 0
    while pending:
        index = pending.pop()
        node = nodes[index]
        indices = node.indexes
        start = [output[j] for j in indices]
        end = [proposal[j] for j in indices]
        if all(np.array_equal(a, b) for a, b in zip(start, end, strict=True)):
            continue
        for weight in (1.0, 1 - 0.6 * guard):
            trial = output.copy()
            for j, path in zip(indices, blend(start, end, weight), strict=True):
                trial[j] = path
            if valid_variant(signature, quality_signature(trial)):
                output = trial
                count += len(indices)
                break
        else:
            pending.extend(reversed(children[index]))
    return output, count


def marks_clear(curves, body_count):
    from scipy.spatial.distance import cdist

    body = np.concatenate([arc_samples(path, 32) for path in curves[:body_count]])
    marks = [arc_samples(path, 32) for path in curves[body_count:]]
    return (all(cdist(mark, body).min() >= 3.5 for mark in marks)
            and (len(marks) != 2 or cdist(*marks).min() >= 3.0))


def mark_topology(before, after, body_count):
    old = quality_signature(before)
    new = quality_signature(after)
    return (all(value == 0 for (_, j), value in new["crossings"].items() if j >= body_count)
            and new["self_crossings"][body_count:] == old["self_crossings"][body_count:]
            and new["outside"] <= old["outside"])


def blend(first, second, strength):
    if not strength:
        return first
    if strength == 1:
        return second
    return [
        a + strength * (b - a) if a.shape == b.shape else
        polyline((1 - strength) * arc_samples(a, 26) + strength * arc_samples(b, 26), smooth=True)
        for a, b in zip(first, second, strict=True)
    ]
