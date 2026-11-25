"""Learn residual handwriting styles relative to the existing Plotter baseline."""

from functools import lru_cache

import numpy as np
from scipy.linalg import lstsq
from scipy.spatial.distance import cdist

from ..geometry import glyph_transform
from ..phase2.model import kernel, kernel_predict, predict, train, weighted_ridge
from ..phase12.curves import encode_pairs, quality_signature, valid_variant
from ..phase21.model import spline_delta
from ..stroke_metrics import chamfer, sample_curve

NATIVE = ("stroke_rbf", "hierarchical", "gnn")
METHODS = (*NATIVE, "geometry", "sdt_writer")


def family(c):
    return (
        "hiragana"
        if "ぁ" <= c <= "ゖ"
        else "katakana"
        if "ァ" <= c <= "ヺ" or c == "ー"
        else "kanji"
    )


def typical(values, default):
    return float(np.median(values)) if len(values) else default


def layout(rows, analyses):
    horizontal = []
    sizes = {name: [] for name in ("hiragana", "katakana", "kanji")}
    linespacing = []
    slopes = []
    for page, meta in enumerate(analyses):
        if meta["orientation"] != "horizontal":
            continue
        chosen = [r for r in rows if r["page"] == page]
        median = typical(
            [
                r["box"][3] - r["box"][1]
                for r in chosen
                if family(r["character"]) == "kanji"
            ],
            0.0,
        )
        if median < 3:
            continue
        centers = []
        for line in range(len(meta["lines"])):
            items = sorted(
                (r for r in chosen if r["line"] == line), key=lambda r: r["index"]
            )
            for r in items:
                sizes[family(r["character"])].append(
                    (r["box"][3] - r["box"][1]) / median
                )
            origins = [r["original_polygon"] for r in items]
            if len(origins) > 3:
                mids = np.mean(origins, axis=1)
                if np.ptp(mids[:, 0]) > 1:
                    slopes.append(float(np.polyfit(mids[:, 0], mids[:, 1], 1)[0]))
            if len(items):
                centers.append(np.median([r["box"][1] for r in items]))
            for a, b in zip(items, items[1:]):
                if b["index"] - a["index"] == 1:
                    horizontal.append((b["box"][0] - a["box"][2]) / median)
        linespacing.extend(np.diff(centers) / median)
    return {
        "ink_gap_over_kanji_height": typical(horizontal, 0.11),
        "script_ink_heights": {k: typical(v, 1.0) for k, v in sizes.items()},
        "line_pitch_over_kanji_height": typical(linespacing, 0.0)
        if linespacing
        else None,
        "ink_baseline_slope": typical(slopes, 0.0),
        "samples": {
            "gaps": len(horizontal),
            "line_pitches": len(linespacing),
            "slopes": len(slopes),
        },
    }


class StyleEngine:
    def __init__(self, generator):
        self.gen = generator

    @lru_cache(maxsize=4000)
    def base_labels(self, character):
        return encode_pairs(
            self.gen.glyphs[character], self.gen.canonical(character)[0]
        )

    def residual(self, row):
        g, local = self.base_labels(row["character"])
        return {
            **row,
            "global": np.asarray(row["global"]) - g,
            "local": np.asarray(row["local"]) - local,
        }

    def train(
        self, rows, analyses, provenance, seed=22426, *, signature=None, prior=None,
        include_native=True,
    ):
        if len(rows) < 3:
            raise ValueError(
                "At least three reliable character regions are needed to learn a style"
            )
        samples = [self.residual(r) for r in rows]
        features = self.gen.features
        grouped = {}
        for row in samples:
            grouped.setdefault(row["character"], []).append(row)
        items = []
        repeat = []
        for c, group in grouped.items():
            w = [r["confidence"] for r in group]
            loc = [r["local"] for r in group]
            glo = [r["global"] for r in group]
            local_mean = np.average(loc, axis=0, weights=w)
            global_mean = np.average(glo, axis=0, weights=w)
            if len(group) >= 2:
                repeat.extend(x - global_mean for x in glo)
            items.append(
                (c, {"confidence": max(w), "global": global_mean, "local": local_mean})
            )
        native = train(items, features, seed, methods=NATIVE) if include_native else None
        weights = np.array([r["confidence"] for _, r in items])
        expected = np.average([r["global"] for _, r in items], axis=0, weights=weights)
        inputs = np.vstack([features(c)["style"] for c, _ in items])
        ls = np.vstack([r["local"] for _, r in items])
        per_stroke = np.repeat(weights, [len(r["local"]) for _, r in items])
        mean = weighted_ridge(inputs, ls, per_stroke, 13.0).tolist()
        local_features = np.vstack([features(c)["stroke"][:, :27] for c, _ in items])
        translation = kernel(
            local_features, ls - inputs @ np.array(mean), per_stroke, seed
        )
        vec = np.r_[expected, np.ravel(mean)]
        signature_info = (
            {"value": signature.tolist(), "used": prior is not None}
            if signature is not None
            else None
        )
        if prior is not None:
            projected = 0.64 * vec + 0.36 * prior
        else:
            projected = vec
        repeats = {"occurrences_after_grouping": len(repeat), "covariance": None}
        if len(repeat) >= 12:
            repeats["covariance"] = np.cov(np.stack(repeat), rowvar=False).tolist()
        return {
            "schema_version": 1,
            "kind": "plotter_image_writer_profile",
            "writer": provenance,
            "trained_characters": sorted(grouped),
            "known_instances": len(rows),
            "baseline_sha256": self.gen.model_hash,
            "seed": seed,
            "layout": layout(rows, analyses),
            "mean_geometry": {
                "global": expected.tolist(),
                "style": mean,
                "local_kernel": translation,
            },
            "sdt_writer": {
                "geometry_vector": projected.tolist(),
                "embedding": signature_info,
            },
            "native": native,
            "observed_static_repeats": repeats,
            "samples": [
                {
                    "character": r["character"],
                    "page": r["page"],
                    "box": r["box"],
                    "original_polygon": r["original_polygon"],
                    "confidence": r["confidence"],
                }
                for r in rows
            ],
        }

    def deformation(self, profile, char, method):
        block = self.gen.features(char)
        if method in NATIVE:
            return predict(profile["native"], block, method)
        geometry = profile["mean_geometry"]
        global_shape, local = np.array(geometry["global"]), np.array(geometry["style"])
        if method == "sdt_writer":
            vector = np.array(profile["sdt_writer"]["geometry_vector"])
            global_shape, local = vector[:6], vector[6:].reshape(local.shape)
        return global_shape, block["style"] @ local + kernel_predict(
            geometry["local_kernel"], block["stroke"][:, :27]
        )

    def transform(self, profile, char, curves, method, strength, guard=1.0):
        g, local = self.deformation(profile, char, method)
        g = np.clip(g, -22, 22)
        local = np.clip(local, -13, 13)
        signature = quality_signature(curves) if guard else None
        for gain in (1.0, 1.0 - 0.34 * guard, 1.0 - 0.68 * guard, 0.13):
            amount = strength * gain
            candidate = [
                glyph_transform(c, g * amount)
                + amount * spline_delta(delta.reshape((6, 2)), len(c))
                for c, delta in zip(curves, local, strict=True)
            ]
            if not guard or valid_variant(signature, quality_signature(candidate)):
                return candidate, amount
        return curves, 0.0


def writer_prior(embeddings, profiles):
    features = np.stack(embeddings)
    x = features - features.mean(axis=0)
    vectors = np.array([p["sdt_writer"]["geometry_vector"] for p in profiles])
    center = vectors.mean(axis=0)
    alpha = lstsq(x @ x.T + np.eye(len(x)) * 0.45, vectors - center)[0]
    return {
        "center": center.tolist(),
        "embedding_mean": features.mean(axis=0).tolist(),
        "basis": x.tolist(),
        "alpha": alpha.tolist(),
    }


def lookup_prior(prior, signature):
    return np.asarray(prior["center"]) + (
        (signature - prior["embedding_mean"])
        @ np.asarray(prior["basis"]).T
        @ np.asarray(prior["alpha"])
    )


def ink_distance(curves, row):
    points = np.concatenate([sample_curve(c, 40) for c in curves])
    return chamfer(cdist(points, row["ink_skeleton"]))
