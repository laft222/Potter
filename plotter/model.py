"""Writer deformation model with matched statistical and nonlinear regression stages."""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from .data import kana_family
from .geometry import (
    GLOBAL_IDENTITY,
    STROKE_IDENTITY,
    deform,
    project_structure,
    stroke_descriptor,
    stroke_family,
)

LOG = logging.getLogger(__name__)
METHODS = ("reference", "global", "stroke_geometry", "nonlinear", "structure", "hybrid")
MODEL_VERSION = 1
BASE_RADIUS = 1.5
VARIATION_SOURCE = "regularized across-glyph fit residuals; repeat handwriting is unobserved"
GLOBAL_LIMITS = np.array([19, 19, 35, 35, 25, 25])
LOCAL_LIMITS = np.array([17, 17, 32, 32, 29, 29, 29, 29])


@dataclass(frozen=True)
class Prediction:
    global_params: np.ndarray
    local_params: np.ndarray
    radii: np.ndarray
    confidence: float | None = None

    def curves(self, glyph):
        return [deform(s, self.global_params, p) for s, p in zip(glyph.strokes, self.local_params)]


def weighted_average(values, weights):
    return np.average(values, weights=weights, axis=0)


def category_mean(values, weights, categories, prior):
    values, weights = np.asarray(values), np.asarray(weights)
    mean = weighted_average(values, weights)
    by_category = {}
    for category in sorted(set(categories)):
        matches = np.array([key == category for key in categories])
        category_weight = weights[matches].sum()
        total = (values[matches] * weights[matches, None]).sum(axis=0)
        by_category[category] = ((total + prior * mean) / (category_weight + prior)).tolist()
    return {"mean": mean.tolist(), "categories": by_category}


def category_lookup(model, category):
    return np.asarray(model["categories"].get(category, model["mean"]))


def script(character):
    code = ord(character)
    if 0x3040 <= code < 0x30a0:
        return "hiragana"
    if 0x30a0 <= code < 0x3100:
        return "katakana"
    return "other"


def low_rank_modes(data, weights, max_modes=4):
    centered = data - weighted_average(data, weights)
    covariance = (centered.T * weights) @ centered / weights.sum()
    eigenvalues, vectors = np.linalg.eigh(covariance)
    keep = np.argsort(eigenvalues)[::-1][:max_modes]
    return (np.sqrt(np.maximum(eigenvalues[keep], 0))[:, None] * vectors[:, keep].T).tolist()


def rbf(x, y, distance_scale):
    return np.exp(-cdist(x, y, "sqeuclidean") / distance_scale)


def fit_kernel(features, values, weights, groups, families, baseline):
    columns = features.shape[1]
    unique = sorted(set(groups))
    partitions = [set(unique[i::min(5, len(unique))]) for i in range(min(5, len(unique)))]
    candidates = ((.45, .25), (.95, .35), (2.0, .55), (3.5, .95))
    errors = np.zeros(len(candidates))
    for partition in partitions if len(partitions) >= 3 else []:
        test = np.array([char in partition for char in groups])
        train = ~test
        fold_families = np.asarray(families)[train].tolist()
        fold_baseline = category_mean(values[train], weights[train], fold_families, prior=1.3)
        residuals = values - np.array([category_lookup(fold_baseline, label) for label in families])
        fold_center = weighted_average(features[train], weights[train])
        fold_spread = np.maximum(np.std(features[train], axis=0), .08)
        x_train = (features[train] - fold_center) / fold_spread
        x_test = (features[test] - fold_center) / fold_spread
        for index, (gamma, alpha) in enumerate(candidates):
            scale = columns * gamma
            kernel = rbf(x_train, x_train, scale)
            dual = solve(kernel + np.diag(alpha / weights[train]), residuals[train], assume_a="pos")
            pred = rbf(x_test, x_train, scale) @ dual
            errors[index] += float(np.sum(weights[test, None] * (pred - residuals[test])**2))
    index = int(np.argmin(errors)) if len(partitions) >= 3 else 2
    gamma, alpha = candidates[index]
    center = weighted_average(features, weights)
    spread = np.maximum(np.std(features, axis=0), .08)
    normalized = (features - center) / spread
    scale = columns * gamma
    kernel = rbf(normalized, normalized, scale)
    residuals = values - np.array([category_lookup(baseline, label) for label in families])
    dual = solve(kernel + np.diag(alpha / weights), residuals, assume_a="pos")
    return {"mean": center.tolist(), "std": spread.tolist(), "support": normalized.tolist(),
            "dual": dual.tolist(), "distance_scale": scale, "ridge": alpha,
            "tuning": "grouped training-only validation of ridge residual regression",
            "validation_sse": errors.tolist() if len(partitions) >= 3 else None}


def kernel_predict(model, features):
    x = (features - model["mean"]) / model["std"]
    return rbf(x, np.array(model["support"]), model["distance_scale"]) @ np.array(model["dual"])


def fit_model(examples, manifest, statistics_only=False, *, learn_width=True):
    if set(examples).difference(manifest["train"]):
        raise ValueError("Fitting records contain glyphs outside the declared training split")
    if len(examples) < 4:
        raise ValueError("At least four usable glyph alignments are required to learn a model")
    weights, globals_, scripts = [], [], []
    features, local, radii, families, groups, stroke_weights = [], [], [], [], [], []
    for character, (glyph, fit) in examples.items():
        weight = max(.15, fit.confidence) ** 1.4
        weights.append(weight)
        globals_.append(fit.global_params)
        scripts.append(script(character))
        for i, stroke in enumerate(glyph.strokes):
            features.append(stroke_descriptor(glyph, i))
            local.append(fit.local_params[i])
            if learn_width:
                radii.append(fit.radii[i])
            families.append(stroke_family(stroke))
            groups.append(kana_family(character))
            stroke_weights.append(weight / np.sqrt(len(glyph.strokes)))

    features, local, weights, stroke_weights = map(np.asarray, (features, local, weights, stroke_weights))
    global_model = category_mean(globals_, weights, scripts, prior=1.4)
    global_residual = globals_ - np.array([category_lookup(global_model, s) for s in scripts])
    local_model = category_mean(local, stroke_weights, families, prior=1.3)
    local_residual = local - np.array([category_lookup(local_model, f) for f in families])
    hybrid = None if statistics_only else fit_kernel(features, local, stroke_weights, groups, families, local_model)
    fitted = np.zeros_like(local_residual) if hybrid is None else kernel_predict(hybrid, features)
    # Residual modes couple whole-stroke parameters and share a glyph-level affine draw.
    model = {
        "schema_version": MODEL_VERSION, "kind": "plotter-writer-model", "writer": manifest["writer"],
        "reference": manifest["reference"], "split_id": manifest["split_id"],
        "used_training_characters": list(examples), "settings": manifest["settings"],
        "global": global_model, "local": local_model,
        **({"width": category_mean(radii, stroke_weights, families, prior=1.3)} if learn_width
           else {"geometry_only": True}),
        "kernel": hybrid, "variation": {
            "source": VARIATION_SOURCE,
            "global_modes": low_rank_modes(global_residual, weights),
            "stroke_modes": low_rank_modes(local_residual - fitted, stroke_weights),
        },
    }
    LOG.info("Learned %s from %d glyphs and %d strokes", "statistical stages" if statistics_only else
             "statistical stages and hybrid", len(examples), len(features))
    return model


def available_methods(model):
    return METHODS if model.get("kernel") else METHODS[:-1]


def validate_model(model):
    if model.get("schema_version") != MODEL_VERSION or model.get("kind") != "plotter-writer-model":
        raise ValueError("Unsupported plotter writer model")
    expected = {"global": 6, "local": 8}
    if not model.get("geometry_only"):
        expected["width"] = 7
    for key, size in expected.items():
        values = [model[key]["mean"], *model[key]["categories"].values()]
        array = np.asarray(values)
        if array.ndim != 2 or array.shape[1] != size or not np.all(np.isfinite(array)):
            raise ValueError(f"Invalid model parameters: {key}")
    for key, size in (("global_modes", 6), ("stroke_modes", 8)):
        array = np.asarray(model["variation"][key])
        if array.ndim != 2 or array.shape[1] != size or not np.all(np.isfinite(array)):
            raise ValueError(f"Invalid variation parameters: {key}")
    kernel = model["kernel"]
    if kernel is not None:
        support = np.asarray(kernel["support"])
        dual = np.asarray(kernel["dual"])
        mean, spread = np.array(kernel["mean"]), np.array(kernel["std"])
        arrays = (support, dual, mean, spread)
        if (support.ndim != 2 or dual.shape != (len(support), 8)
                or mean.shape != (support.shape[1],) or spread.shape != mean.shape
                or np.any(spread <= 0) or not np.isfinite(kernel["distance_scale"])
                or kernel["distance_scale"] <= 0 or any(not np.all(np.isfinite(a)) for a in arrays)):
            raise ValueError("Invalid kernel parameters")
    return model


def generate(glyph, model, method="hybrid", seed=2026, variant=0, strength=.7):
    if method not in available_methods(model):
        raise ValueError(f"Method unavailable in this model: {method}")
    level = METHODS.index(method)
    families = [stroke_family(s) for s in glyph.strokes]
    global_params = GLOBAL_IDENTITY.copy() if level == 0 else category_lookup(model["global"], script(glyph.character))
    local = (np.tile(STROKE_IDENTITY, (len(families), 1)) if level < 2 else
             np.array([category_lookup(model["local"], label) for label in families]))
    if model.get("geometry_only"):
        radii = np.full((len(families), 7), .65)  # Display convention only.
    else:
        # The same calibrated width predictor is shared by the Phase 1 methods.
        radii = np.array([category_lookup(model["width"], label) for label in families])
    if level < 3:
        local[:, 4:] = 0
    if method == "hybrid":
        features = np.array([stroke_descriptor(glyph, i) for i in range(len(families))])
        local += kernel_predict(model["kernel"], features)
    if variant and strength:
        rng = np.random.default_rng(np.random.SeedSequence([seed, ord(glyph.character), variant]))
        if level >= 1:
            modes = np.array(model["variation"]["global_modes"])
            global_params += strength * np.clip(rng.normal(size=len(modes)), -2, 2) @ modes
        if level >= 2:
            modes = np.array(model["variation"]["stroke_modes"])
            shared = rng.normal(size=len(modes))
            each = rng.normal(size=(len(families), len(modes)))
            draws = np.clip(.55 * shared + .83 * each, -2, 2)
            delta = strength * draws @ modes
            if level < 3:
                delta[:, 4:] = 0
            local += delta
    global_params = np.clip(global_params, -GLOBAL_LIMITS, GLOBAL_LIMITS)
    local = np.clip(local, -LOCAL_LIMITS, LOCAL_LIMITS)
    if level >= 4:
        local = project_structure(glyph, global_params, local)
    return Prediction(global_params, local, radii)


def reference_prediction(glyph):
    count = len(glyph.strokes)
    return Prediction(GLOBAL_IDENTITY, np.tile(STROKE_IDENTITY, (count, 1)),
                      np.full((count, 7), BASE_RADIUS))
