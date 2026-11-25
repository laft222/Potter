"""Generate component paths, then solve bounded relations between sibling parts."""

from collections import defaultdict

import numpy as np

from ..data import digest, read_json
from ..geometry import arc_samples
from ..phase2.data import read_pack
from ..phase12.curves import quality_signature
from ..phase23.geometry import polyline
from ..phase24.model import StyleEngine
from ..phase27.shape import Exemplars
from .graph import SAMPLES, load_graph, predict_graph
from .model import paths_of, vector
from .tree import (
    component_key,
    connections,
    dimensions,
    info,
    place,
    placements,
    shape_boxes,
)


def local_samples(parts, box):
    return np.stack([vector(arc_samples(p, SAMPLES), box) for p in parts])


def maps(paths, old, new):
    return [
        (p - old.mean(0)) * dimensions(new) / dimensions(old) + new.mean(0)
        for p in paths
    ]


def data_points(x, box):
    return x * dimensions(box) + box.mean(0)


class ComponentBank:
    def __init__(self, records, structures):
        self.at = defaultdict(list)
        self.similar = defaultdict(list)
        self.writer_pose = defaultdict(list)
        for r in records:
            t = structures[r["character"]]
            paths = paths_of(r)
            boxes = shape_boxes(t["nodes"], [arc_samples(p, 28) for p in paths])
            labels = placements(t["nodes"], t["boxes"], boxes)
            self.writer_pose[r["writer"]].append(labels[0])
            for i, n in enumerate(t["nodes"]):
                key = component_key(n)
                if key is None and n.kind != "stroke":
                    continue
                ids = n.indexes
                source = local_samples([paths[j] for j in ids], boxes[i])
                ref = np.stack(
                    [
                        vector(
                            t["samples"][j][
                                np.linspace(0, 27, SAMPLES).round().astype(int)
                            ],
                            t["boxes"][i],
                        )
                        for j in ids
                    ]
                )
                entry = (
                    r["sample"],
                    r["writer"],
                    r["character"],
                    n.key,
                    t["features"][i],
                    ref,
                    source,
                    float(r["confidence"]),
                )
                if key:
                    self.at[key].append(entry)
                self.similar[n.kind == "stroke", len(ids)].append(entry)

    def has(self, n):
        return len(self.at.get(component_key(n), ()))

    def choose(self, tree, i, writer, similar=False):
        node = tree["nodes"][i]
        items = self.at.get(component_key(node), ())
        route = "observed"
        if not items and similar:
            items = self.similar[node.kind == "stroke", len(node.indexes)]
            route = "shape_neighbor"
        if not items:
            return None
        query = np.stack(
            [
                vector(
                    tree["samples"][j][np.linspace(0, 27, SAMPLES).round().astype(int)],
                    tree["boxes"][i],
                )
                for j in node.indexes
            ]
        )
        geometry = np.stack([x[5] for x in items])
        context = np.stack([x[4][1:16] for x in items])
        shape = np.sqrt(((geometry - query) ** 2).mean(axis=(1, 2, 3)))
        dist = np.sqrt(((context - tree["features"][i, 1:16]) ** 2).mean(axis=1))
        quality = np.array([x[7] for x in items])
        mismatch = np.array([writer is not None and x[1] != writer for x in items])
        ranking = shape + 0.35 * dist + 0.11 * (1 - quality) + 0.10 * mismatch
        ids = np.argsort(ranking)[:5]
        accept = 0.10 if route == "shape_neighbor" else 0.27
        if shape[ids[0]] > accept:
            return None
        shortlist = [
            items[j]
            for j in ids
            if shape[j] <= accept and ranking[j] <= ranking[ids[0]] + 0.085
        ]
        return shortlist, route


def recursive(tree, boxes, baseline, bank, writer, mode):
    nodes = tree["nodes"]
    a_box = shape_boxes(nodes, [arc_samples(p, 28) for p in baseline])
    output = [None] * len(baseline)
    source = {}
    stack = [0]
    while stack:
        i = stack.pop()
        node = nodes[i]
        children = tree["children"][i]
        # Recurse through composite roots. Fully observed components can supply actual stroke geometry.
        atomic_part = all(nodes[j].kind == "stroke" for j in children)
        match = (
            None
            if i == 0
            else bank.choose(tree, i, writer, similar=mode == "c" and atomic_part)
        )
        if (
            match
            and node.kind != "stroke"
            and len(node.indexes) == len(nodes[node.parent].indexes)
            and any(bank.has(nodes[j]) for j in children)
        ):
            match = None
        if match:
            candidates, route = match
            sample = candidates[0]
            chosen = sample[6]
            if mode != "c":
                chosen = 0.72 * chosen + 0.28 * np.mean(
                    [r[6] for r in candidates], axis=0
                )
            for k, stroke in enumerate(node.indexes):
                output[stroke] = polyline(data_points(chosen[k], boxes[i]), smooth=True)
            source[node.key] = {
                "route": route,
                "sample": sample[0],
                "writer": sample[1],
                "character": sample[2],
                "source_node": sample[3],
            }
        elif children:
            stack.extend(reversed(children))
            source[node.key] = {"route": "decompose"}
        else:
            idx = node.indexes[0]
            output[idx] = maps([baseline[idx]], a_box[i], boxes[i])[0]
            source[node.key] = {"route": "deformation_fallback"}
    return output, source


def edges_of_group(tree):
    group = {}
    top = tree["children"][0]
    for i, k in enumerate(top):
        for j in tree["nodes"][k].indexes:
            group[j] = i
    return group, top


def optimize(tree, paths):
    """Weighted least squares over component translations, including observed open space."""
    gid, top = edges_of_group(tree)
    if len(top) < 2:
        return paths, 0
    n = len(top)
    q = [arc_samples(p, 28) for p in paths]
    expected = tree["samples"]
    rows = list(np.eye(n) * 1.25)
    targets = [np.zeros(2) for _ in range(n)]
    applied = 0

    def constraint(a, b, delta, risk):
        nonlocal applied
        rule = np.zeros(n)
        rule[a] = risk
        rule[b] = -risk
        rows.append(rule)
        targets.append(np.clip(delta, -7.0, 7.0) * risk)
        applied += 1

    for a, b, cross, point in connections(expected):
        x, y = gid[a], gid[b]
        if x == y:
            continue
        p = np.asarray(point)
        i = np.argmin(np.linalg.norm(expected[a] - p, axis=1))
        j = np.argmin(np.linalg.norm(expected[b] - p, axis=1))
        d = q[b][j] - q[a][i]
        if np.linalg.norm(d) > 1.45:
            constraint(x, y, d, 1.2 if cross else 0.84)
    now = shape_boxes(tree["nodes"], q)
    ref = tree["boxes"]
    for a, i in enumerate(top):
        for b, j in enumerate(top[:a]):
            for axis in (0, 1):
                flip = ref[i].mean(0)[axis] < ref[j].mean(0)[axis]
                t, s = (i, j) if flip else (j, i)
                old = ref[s, 0, axis] - ref[t, 1, axis]
                new = now[s, 0, axis] - now[t, 1, axis]
                if old > 3.0 and new < 0.22 * old:
                    d = np.zeros(2)
                    d[axis] = (0.22 * old - new) * (-1 if flip else 1)
                    constraint(a, b, d, 0.95)
    delta = np.clip(
        np.linalg.lstsq(np.asarray(rows), np.asarray(targets), rcond=None)[0], -4.5, 4.5
    )
    return [p + delta[gid[i]] for i, p in enumerate(paths)], applied


def signature(paths):
    q = quality_signature(paths)
    return (q["crossings"], q["connections"], sum(q["self_crossings"]))


def integrity(base, trial):
    ac, al, aself = base
    bc, bl, bself = trial
    crossed = sum(ac[k] != bc[k] for k in ac)
    lost = sum(al[k] and not bl[k] and ac[k] == 0 for k in al)
    added = max(0, bself - aself)
    return crossed + lost + added


def guarded(baseline, candidate, reference):
    original = signature(reference)
    before = signature(baseline)
    ceiling = integrity(original, before)
    if integrity(original, signature(candidate)) <= ceiling:
        return candidate, 1.0
    a = [arc_samples(p, 29) for p in baseline]
    b = [arc_samples(p, 29) for p in candidate]
    for gain in (0.7, 0.45, 0.22):
        mix = [
            polyline(x + gain * (y - x), smooth=True) for x, y in zip(a, b, strict=True)
        ]
        if integrity(original, signature(mix)) <= ceiling:
            return mix, gain
    return baseline, 0.0


class Engine:
    def __init__(self, study, budget=None):
        self.study = study
        self.gen = study.generator()
        file = study.out / "model.json.gz"
        saved = read_pack(file)
        if saved["legacy_sha256"] != self.gen.model_hash or saved[
            "fit_sha256"
        ] != digest(study.out / "fit.json.gz"):
            raise ValueError("Training inputs changed; rebuild Phase 2.8")
        self.sha = digest(file)
        self.budget = saved["full_budget"] if budget is None else budget
        self.full = saved["full_budget"]
        chosen = saved["budgets"][str(self.budget)]
        self.trained_characters = frozenset(chosen["characters"])
        self.pose = np.array(chosen["pose"])
        self.profile = chosen["profile"]
        self.styler = StyleEngine(self.gen)
        self.network = load_graph(saved["graph"]) if self.budget == self.full else None
        self.records = [
            r
            for r in read_pack(study.out / "fit.json.gz")
            if r["character"] in self.trained_characters
        ]
        self.structures = {c: info(self.gen.glyphs[c]) for c in chosen["characters"]}
        self.library = ComponentBank(self.records, self.structures)
        self.previous = Exemplars(self.gen, self.records)
        self.predictions = {}
        rec = study.out / "recommendation.json"
        self.recommendation = read_json(rec)["by_complexity"] if rec.is_file() else {}

    def structure(self, char):
        if char not in self.structures:
            self.structures[char] = info(self.gen.glyphs[char])
        return self.structures[char]

    def coverage(self, char):
        t = self.structure(char)
        named = [n for n in t["nodes"] if n.kind == "component" and n.element]
        counts = [self.library.has(n) for n in named]
        strokes = [self.library.has(n) for n in t["nodes"] if n.kind == "stroke"]
        return float(np.mean(np.array(counts or strokes) > 0)), len(named)

    def glyph(self, char, method, writer=None):
        key = (char, method, writer)
        if key not in self.predictions:
            self.predictions[key] = self.build(char, method, writer)
        return self.predictions[key]

    def build(self, char, method, writer):
        from .model import complexity

        glyph = self.gen.glyphs[char]
        t = self.structure(char)
        ref = [s.cubics for s in glyph.strokes]
        original = self.gen.canonical(char)[0]
        base, _ = self.styler.transform(
            self.profile, char, original, "geometry", 1.0, 0.0
        )
        notes = {"method": method, "routes": {}}
        if method == "auto":
            use = self.recommendation.get(complexity(len(ref)), "a")
            curves, notes = self.glyph(char, use, writer)
            return curves, {**notes, "selected": use, "method": "auto"}
        if method == "a":
            return base, notes
        if method == "b":
            curves, from_previous = self.previous.predict(char)
            return curves, {**notes, "previous": from_previous}
        system = t["features"] @ self.pose
        writer_prior = self.library.writer_pose.get(writer, [])
        if writer_prior:
            system[0] += (
                0.38
                * len(writer_prior)
                / (12 + len(writer_prior))
                * (np.median(writer_prior, axis=0) - system[0])
            )
        canvas = np.array([[0.0, 0.0], [109.0, 109.0]])
        fresh = place(canvas, t["nodes"], t["boxes"], system)
        if method == "c":
            fresh = shape_boxes(t["nodes"], [arc_samples(p, 28) for p in base])
        if method == "e":
            if self.network is None:
                raise ValueError("GNN requires the full training budget")
            neural = predict_graph(self.network, t)
            fresh = place(
                canvas, t["nodes"], t["boxes"], 0.40 * system + 0.60 * neural[:, :4]
            )
            curves = [None] * len(ref)
            for i, node in enumerate(t["nodes"]):
                if node.kind == "stroke":
                    j = node.indexes[0]
                    samples = arc_samples(ref[j], SAMPLES)
                    normal = vector(samples, t["boxes"][i])
                    perturb = np.clip(neural[i, 4:].reshape(SAMPLES, 2), -0.32, 0.32)
                    curves[j] = polyline(
                        data_points(normal + 0.68 * perturb, fresh[i]), smooth=True
                    )
            return curves, {
                **notes,
                "roles": "typed_message_passing",
                "planned_boxes": fresh.tolist(),
            }
        curves, routes = recursive(t, fresh, base, self.library, writer, method)
        notes.update({"routes": routes, "planned_boxes": fresh.tolist()})
        if method == "f":
            adjusted, n = optimize(t, curves)
            curves, gain = guarded(base, adjusted, ref)
            notes.update({"relation_constraints": n, "retained_fraction": gain})
        return curves, notes
