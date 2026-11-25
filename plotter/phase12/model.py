"""Shared population deformation plus a continuous writer residual embedding."""

from collections import defaultdict

import numpy as np
from scipy.linalg import solve

from ..data import kana_family
from ..model import (
    category_lookup,
    category_mean,
    fit_kernel,
    kernel_predict,
    low_rank_modes,
)
from .curves import (
    KNOTS,
    LABEL_SIZE,
    LOCAL_SIZE,
    correct_connections,
    quality_signature,
    valid_variant,
    warp_glyph,
)
from .features import FEATURE_VERSION
from .neural import fit_neural, neural_predict

VERSION = 1
METHODS = ("statistics", "rbf_legacy", "rbf_roles", "rbf_curves", "rbf", "mlp", "gnn")
FEATURE_FOR_METHOD = {"statistics": "legacy", "rbf_legacy": "legacy", "rbf_roles": "roles",
                      "rbf_curves": "curves", "rbf": "full", "mlp": "full", "gnn": "full"}
GLOBAL_LIMITS = np.array([23, 23, 39, 39, 28, 28])
WRITER_RIDGE = .62


def labels(sample):
    local = np.asarray(sample["local"], dtype=float)
    global_params = np.asarray(sample["global"], dtype=float)
    if local.ndim != 2 or local.shape[1] != LOCAL_SIZE or global_params.shape != (6,):
        raise ValueError("Invalid stroke deformation labels")
    if not np.isfinite(local).all() or not np.isfinite(global_params).all():
        raise ValueError("Non-finite deformation label")
    return np.column_stack((np.tile(global_params, (len(local), 1)), local))


def by_writer_and_character(samples):
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["writer"], sample["character"]].append(sample)
    return groups


def writer_means(samples):
    rows = []
    for (writer, char), group in by_writer_and_character(samples).items():
        weights = np.array([s["confidence"] for s in group])
        value = np.average(np.array([labels(s) for s in group]), axis=0, weights=weights)
        rows.append((writer, char, value, float(weights.mean())))
    return rows


def summarize_population(samples, features):
    chars = defaultdict(list)
    for writer, char, values, confidence in writer_means(samples):
        chars[char].append((values, confidence))
    ordered = sorted(chars)
    blocks = [features(c) for c in ordered]
    means, weights, groups, families = [], [], [], []
    for char, block in zip(ordered, blocks):
        entries = chars[char]
        fit_weights = np.array([confidence**1.4 for _, confidence in entries])
        value = np.average(np.array([v for v, _ in entries]), axis=0, weights=fit_weights)
        means.extend(value)
        weights.extend([fit_weights.mean()*np.sqrt(len(entries)/len(value))]*len(value))
        groups.extend([kana_family(char)]*len(value))
        families.extend(block["family"])
    y = np.asarray(means)
    weights = np.asarray(weights)
    return blocks, y, weights, groups, families


def train_population(samples, features, seed, methods=METHODS):
    blocks, y, w, groups, families = summarize_population(samples, features)
    if len(set(groups)) < 3:
        raise ValueError("At least three kana families are needed to train the shared model")
    baseline = category_mean(y, w, families, prior=1.25)
    residual = y - np.array([category_lookup(baseline, family) for family in families])
    models = {}
    for method in methods:
        feature = FEATURE_FOR_METHOD[method]
        x = np.vstack([piece[feature] for piece in blocks])
        if method.startswith("rbf"):
            model = fit_kernel(x, y, w, groups, families, baseline)
        elif method in {"mlp", "gnn"}:
            model = fit_neural(x, residual, w, blocks, method, seed)
        else:
            model = None
        models[method] = model
    return {"schema_version": VERSION, "kind": "plotter-kana-population", "feature_version": FEATURE_VERSION,
            "training_writers": sorted({s["writer"] for s in samples}),
            "training_characters": sorted({s["character"] for s in samples}), "baseline": baseline, "models": models}


def population_labels(model, block, method):
    prediction = np.array([category_lookup(model["baseline"], family) for family in block["family"]])
    weights = model["models"][method]
    descriptors = block[FEATURE_FOR_METHOD[method]]
    if method.startswith("rbf"):
        prediction += kernel_predict(weights, descriptors)
    elif method in {"mlp", "gnn"}:
        prediction += neural_predict(weights, descriptors, block)
    return prediction


def adapt_writer(model, support, features, method):
    """Fit a shrinkage regression on style residuals, without a writer lookup table."""
    embedding_size = features(model["training_characters"][0])["adapt"].shape[1]
    if not support:
        return np.zeros((embedding_size, LABEL_SIZE))
    writer_ids = {s["writer"] for s in support}
    if len(writer_ids) != 1:
        raise ValueError("One writer embedding must be inferred from one writer's examples")
    inputs, targets, weights = [], [], []
    for _, char, y, confidence in writer_means(support):
        block = features(char)
        inputs.extend(block["adapt"])
        targets.extend(y - population_labels(model, block, method))
        weights.extend([confidence**1.2/len(y)]*len(y))
    x, y, w = np.asarray(inputs), np.asarray(targets), np.asarray(weights)
    prior = np.full(x.shape[1], WRITER_RIDGE)
    prior[0] *= .62
    return solve(x.T @ (w[:, None]*x) + np.diag(prior), x.T @ (w[:, None]*y), assume_a="pos")


def style_labels(model, block, method, embedding):
    return population_labels(model, block, method) + block["adapt"] @ embedding


def variation_distribution(model, samples, features, method):
    groups = by_writer_and_character(samples)
    direct, weights = [], []
    for entries in groups.values():
        actual = [labels(s) for s in entries if s["kind"] == "observed_pen"]
        if len(actual) >= 2:
            location = np.mean(actual, axis=0)
            for sample in actual:
                direct.extend(sample - location)
                weights.extend([1/(len(actual)*len(sample))]*len(sample))
    if len(direct) >= 4:
        return {"source": "within_writer_glyph_observed_repeats", "mode_rows": low_rank_modes(np.asarray(direct), np.asarray(weights), 7),
                "groups": sum(sum(row["kind"] == "observed_pen" for row in v) >= 2 for v in groups.values())}
    residual, weights = [], []
    for writer in sorted({s["writer"] for s in samples}):
        records = [v for v in samples if v["writer"] == writer]
        embedding = adapt_writer(model, records, features, method)
        for _, char, values, confidence in writer_means(records):
            residual.extend(values - style_labels(model, features(char), method, embedding))
            weights.extend([confidence/len(values)]*len(values))
    return {"source": "across_character_residual_from_proxy_strokes",
            "mode_rows": low_rank_modes(np.asarray(residual), np.asarray(weights), 7), "groups": 0}


def geometry_parameters(values):
    global_params = np.clip(values[:, :6].mean(axis=0), -GLOBAL_LIMITS, GLOBAL_LIMITS)
    local = np.clip(values[:, 6:], -28, 28)
    return global_params, local


def curves_from_labels(glyph, values, constraint=True):
    global_params, local = geometry_parameters(values)
    if constraint:
        local = correct_connections(glyph, global_params, local)
    return warp_glyph(glyph, global_params, local)


def variant(glyph, values, distribution, seed, number, *, strength=.65, occurrence=0, guard=True):
    """Draw low-rank, correlated deformation coefficients and attenuate risky draws."""
    canonical = curves_from_labels(glyph, values)
    if number == 0 or strength == 0:
        return canonical, 0.
    if seed < 0 or number < 0 or occurrence < 0 or not 0 <= strength <= 2:
        raise ValueError("Invalid variation seed, number, or strength")
    rng = np.random.default_rng(np.random.SeedSequence([seed, ord(glyph.character), number, occurrence]))
    modes = np.asarray(distribution["mode_rows"])
    common = rng.normal(size=len(modes))
    per_stroke = rng.normal(size=(len(values), len(modes)))
    delta = np.clip(.60*common+.80*per_stroke, -2.4, 2.4) @ modes
    # Reduce a single large interior displacement without moving the endpoints.
    local = delta[:, 6:].reshape(-1, len(KNOTS), 2).copy()
    local[:, 1:-1] = .65*local[:, 1:-1] + .175*(local[:, :-2]+local[:, 2:])
    delta[:, 6:] = local.reshape(-1, LOCAL_SIZE)
    if not guard:
        return curves_from_labels(glyph, values + strength*delta), 1.
    baseline = quality_signature(canonical)
    for factor in (1., .72, .48, .28, .14):
        candidate = curves_from_labels(glyph, values + strength*factor*delta)
        if valid_variant(baseline, quality_signature(candidate)):
            return candidate, factor
    return canonical, 0.
