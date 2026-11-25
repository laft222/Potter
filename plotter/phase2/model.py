"""Geometry-only affine, component, kernel and graph displacement models."""

from collections import Counter, defaultdict

import numpy as np
from scipy.linalg import lstsq, solve
from scipy.spatial.distance import cdist

from ..model import low_rank_modes
from ..phase12.curves import warp_glyph
from ..phase12.neural import fit_neural, neural_predict
from ..phase13.selection import interpolate, smooth_joins
from .structure import check_change, form_metrics

METHODS = (
    "glyph",
    "stroke_stats",
    "stroke_rbf",
    "component",
    "hierarchical",
    "mlp",
    "gnn",
)
NEURAL = {"mlp", "gnn"}
COMPONENT = {"component", "hierarchical", *NEURAL}
SCHEMA = 1


def coordinates(x, metadata=None):
    if metadata is None:
        mean, spread = x.mean(axis=0), np.maximum(x.std(axis=0), 0.07)
        metadata = (mean.tolist(), spread.tolist())
    return np.clip((x - metadata[0]) / metadata[1], -8, 8), metadata


def weighted_ridge(x, y, w, ridge):
    scale = x.T * w
    penalty = np.eye(x.shape[1]) * ridge
    penalty[0, 0] *= 0.05
    return solve(scale @ x + penalty, scale @ y, assume_a="pos")


def linear(x, y, w, ridge=3.0):
    standardized, meta = coordinates(x)
    design = np.column_stack((np.ones(len(x)), standardized))
    return {"scale": meta, "coef": weighted_ridge(design, y, w, ridge).tolist()}


def linear_predict(model, x):
    standardized, _ = coordinates(x, model["scale"])
    return np.column_stack((np.ones(len(x)), standardized)) @ np.asarray(model["coef"])


def kernel(x, y, w, seed):
    z, meta = coordinates(x)
    random = np.random.default_rng(seed)
    indexes = random.choice(len(z), min(224, len(z)), replace=False)
    anchors = z[indexes]
    scale = max(3.0, z.shape[1] * 1.6)
    design = np.exp(-cdist(z, anchors, "sqeuclidean") / scale)
    regularization = (
        np.exp(-cdist(anchors, anchors, "sqeuclidean") / scale) * 1.65
        + np.eye(len(anchors)) * 1e-3
    )
    mean = np.average(y, axis=0, weights=w)
    weighted = design.T * w
    coefs = solve(
        weighted @ design + regularization, weighted @ (y - mean), assume_a="pos"
    )
    return {
        "scale": meta,
        "anchors": anchors.tolist(),
        "bandwidth": scale,
        "mean": mean.tolist(),
        "coef": coefs.tolist(),
    }


def kernel_predict(model, x):
    z, _ = coordinates(x, model["scale"])
    moments = np.exp(
        -cdist(z, np.asarray(model["anchors"]), "sqeuclidean") / model["bandwidth"]
    )
    return moments @ np.asarray(model["coef"]) + model["mean"]


def key(part):
    return "\x1f".join((part[0], part[1]))


def shrink_mean(values, category, weights, prior):
    accumulated = defaultdict(list)
    for row, label, w in zip(values, category, weights, strict=True):
        accumulated[label].append((w, row * w))
    return {
        label: (sum(t[1] for t in data) / (sum(t[0] for t in data) + prior)).tolist()
        for label, data in accumulated.items()
    }


def component_targets(desc, local):
    target = []
    for _, _, strokes in desc["parts"]:
        a = desc["component_design"][list(strokes)].reshape(-1, 6)
        b = local[list(strokes)].ravel()
        reg = np.diag([0.4, 0.4, 1.7, 1.7, 2.2, 2.2])
        target.append(lstsq(np.vstack((a, reg)), np.r_[b, np.zeros(6)])[0])
    return np.asarray(target)


def component_apply(desc, component):
    out = np.einsum(
        "stkd,sd->stk", desc["component_design"], desc["assignment"] @ component
    )
    return out.reshape(len(out), -1)


def component_predict(model, desc):
    general = linear_predict(model["layout"], desc["component"])
    for i, p in enumerate(desc["parts"]):
        if p[0] in model["token"]:
            general[i] += model["token"][p[0]]
        if key(p) in model["context"]:
            general[i] += model["context"][key(p)]
    return general


def component_fit(blocks, rows, weights):
    chars = [
        component_targets(d, np.asarray(row["local"]))
        for d, row in zip(blocks, rows, strict=True)
    ]
    obs = np.vstack(chars)
    x = np.vstack([d["component"] for d in blocks])
    w = np.repeat(weights, [len(d["parts"]) for d in blocks])
    identities = [p[0] for d in blocks for p in d["parts"]]
    layouts = [key(p) for d in blocks for p in d["parts"]]
    layout = linear(x, obs, w, 3.5)
    errors = obs - linear_predict(layout, x)
    aliases = shrink_mean(errors, identities, w, 5.0)
    context = shrink_mean(
        errors - np.asarray([aliases[k] for k in identities]), layouts, w, 5.0
    )
    return {"layout": layout, "token": aliases, "context": context}


def train(items, store, seed, methods=METHODS):
    if not items:
        raise ValueError("No usable samples")
    chars = [char for char, _ in items]
    rows = [sample for _, sample in items]
    blocks = [store(c) for c in chars]
    w = np.asarray([max(0.05, r["confidence"]) for r in rows])
    model = {
        "schema": SCHEMA,
        "seed": seed,
        "train_characters": sorted(set(chars)),
        "coverage": sorted({p[0] for d in blocks for p in d["parts"]}),
    }
    global_x = np.array([d["global"] for d in blocks])
    model["global"] = linear(global_x, np.array([r["global"] for r in rows]), w, 9.0)
    out = model["models"] = {}
    if set(methods) & COMPONENT:
        model["component"] = component_fit(blocks, rows, w)
    raw = np.vstack([r["local"] for r in rows])
    row_w = np.repeat(w, [len(d["stroke"]) for d in blocks])
    x = np.vstack([d["stroke"] for d in blocks])
    if "stroke_stats" in methods:
        family = [family for d in blocks for family in d["family"]]
        avg = np.average(raw, axis=0, weights=row_w)
        out["stroke_stats"] = {
            "mean": avg.tolist(),
            "family": shrink_mean(raw - avg, family, row_w, 6.0),
        }
    if "stroke_rbf" in methods:
        out["stroke_rbf"] = kernel(x, raw, row_w, seed)
    if set(methods) & {"hierarchical", *NEURAL}:
        components = np.vstack(
            [
                component_apply(d, component_predict(model["component"], d))
                for d in blocks
            ]
        )
        residual = raw - components
        if "hierarchical" in methods:
            out["hierarchical"] = kernel(x, residual, row_w, seed + 9)
        for name in sorted(NEURAL & set(methods)):
            out[name] = fit_neural(x, residual, row_w, blocks, name, seed)
    return model


def predict(model, desc, method, adapter=None):
    global_params = linear_predict(model["global"], desc["global"][None])[0]
    zero = np.zeros((len(desc["stroke"]), 12))
    local = zero
    if method == "stroke_stats":
        group = model["models"][method]
        local = np.array(group["mean"]) + np.asarray(
            [group["family"].get(f, [0] * 12) for f in desc["family"]]
        )
    if method == "stroke_rbf":
        local = kernel_predict(model["models"][method], desc["stroke"])
    if method in COMPONENT:
        local = component_apply(desc, component_predict(model["component"], desc))
        if method == "hierarchical":
            local += kernel_predict(model["models"][method], desc["stroke"])
        if method in NEURAL:
            local += neural_predict(model["models"][method], desc["stroke"], desc)
    if adapter:
        global_params = global_params + np.asarray(adapter["global"])
        local = local + desc["style"] @ np.asarray(adapter["stroke"])
    return np.clip(global_params, -35, 35), np.clip(local, -18, 18)


def adapt(model, items, store, method):
    g, local, x, w = [], [], [], []
    for char, target in items:
        desc = store(char)
        shape, strokes = predict(model, desc, method)
        g.append(np.asarray(target["global"]) - shape)
        local.extend(np.asarray(target["local"]) - strokes)
        x.extend(desc["style"])
        w.extend([target["confidence"]] * len(strokes))
    if not len(g):
        raise ValueError("A writer profile requires at least one ordered sample")
    return {
        "global": np.mean(g, axis=0).tolist(),
        "stroke": weighted_ridge(
            np.asarray(x), np.asarray(local), np.asarray(w), 12.0
        ).tolist(),
        "train_characters": [c for c, _ in items],
    }


def variation_modes(model, items, store, method):
    global_rows, strokes, component, context = [], [], [], []
    for char, r in items:
        block = store(char)
        g, local = predict(model, block, method)
        global_rows.append(np.asarray(r["global"]) - g)
        residual = np.asarray(r["local"]) - local
        comps = component_targets(block, residual)
        context.extend(comps)
        strokes.extend(residual - component_apply(block, comps))
        component.extend([r["confidence"]] * len(comps))
    return {
        "source": "across_character_font_residual_proxy",
        "global": low_rank_modes(
            np.asarray(global_rows), np.asarray([r["confidence"] for _, r in items]), 4
        ),
        "component": low_rank_modes(np.asarray(context), np.asarray(component), 4),
        "stroke": low_rank_modes(np.asarray(strokes), np.ones(len(strokes)), 5),
    }


def diverse(items, store, seed):
    random = np.random.default_rng(seed)
    tie = random.random(len(items))
    coverage = [
        {("part", p[0]) for p in store(c)["parts"]}
        | {("slot", p[0], p[1]) for p in store(c)["parts"]}
        | {("stroke", f) for f in store(c)["family"]}
        for c, _ in items
    ]
    freq = Counter(token for row in coverage for token in row)
    kept, remaining, count = [], set(range(len(items))), Counter()
    for _ in range(min(1000, len(items))):
        i = max(
            remaining,
            key=lambda j: (
                sum(
                    (0.10 + 1 / np.sqrt(freq[t])) / (1 + count[t]) ** 1.05
                    for t in coverage[j]
                )
                / len(coverage[j]) ** 0.55
                + 0.07 * tie[j]
            ),
        )
        kept.append(i)
        remaining.remove(i)
        count.update(coverage[i])
    kept.extend(sorted(remaining))
    return [items[i] for i in kept]


def build_curves(glyph, g, local, style):
    curves = warp_glyph(glyph, g, local)
    if style == "faithful":
        return curves, 1.0
    reference = [s.cubics for s in glyph.strokes]
    initial = form_metrics(reference)
    for amount in (1.0, 0.63, 0.36, 0.16):
        candidate = smooth_joins(warp_glyph(glyph, g * amount, local * amount))
        q = check_change(initial, form_metrics(candidate), strict=False)
        if (
            q["invalid_geometry"] == 0
            and q["self"] == 0
            and q["sharp"] <= 1
            and q["reversals"] <= 2
            and q["changed_crossings"] <= max(1, len(reference) // 8)
            and q["lost_contacts"] <= max(1, len(reference) // 9)
        ):
            return candidate, amount
    return warp_glyph(glyph, g * 0, local * 0), 0.0


def variants(
    glyph, desc, base, distribution, seed, index, strength, occurrence=0, baseline=None
):
    if not index or not strength:
        return base, 0.0
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, index, occurrence, ord(glyph.character)])
    )
    fields = {k: np.asarray(distribution[k]) for k in ("global", "component", "stroke")}

    def draw(field, n):
        return np.clip(rng.normal(size=(n, len(field))), -2, 2) @ field

    g = draw(fields["global"], 1)[0] * 0.65
    component = (
        component_apply(desc, draw(fields["component"], len(desc["parts"]))) * 0.66
    )
    local = component + draw(fields["stroke"], len(base)) * 0.63
    if baseline is None:
        baseline = form_metrics(base)
    neutral = warp_glyph(glyph, g * 0, local * 0)
    changed = warp_glyph(glyph, g * strength, local * strength)
    perturbed = [
        c + new - old for c, new, old in zip(base, changed, neutral, strict=True)
    ]
    for amount in (1.0, 0.72, 0.42, 0.20):
        candidate = interpolate(base, perturbed, amount)
        if not any(check_change(baseline, form_metrics(candidate)).values()):
            return candidate, amount
    return base, 0.0
