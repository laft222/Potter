"""Coverage, locked character partitions and outline-derived training trajectories."""

import gzip
import json
import logging
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from ..data import Reference, WriterFont, atomic_bytes, digest, write_json
from ..geometry import CELL, evaluate, global_design
from ..phase12.curves import field_basis, stroke_breaks, warp_glyph
from ..phase12.data import verify_source
from ..phase14.config import load_settings
from ..raster import at_points, image_points

LOG = logging.getLogger(__name__)
LETTER = "いつもお力添えをいただき、ありがとうございます。\n先日はお時間をいただき、心より感謝申し上げます。\n今後とも、どうぞよろしくお願いいたします。"
EXAMPLES = "木林森清河海礼感謝書心新春時間様所観謝認議鬱"


@dataclass(frozen=True)
class Plan:
    phase14: object
    output: Path
    repertoire: str
    primary: str
    writers: tuple
    other_size: int
    valid: int
    test: int
    budgets: tuple
    confidence: float
    seed: int
    jobs: int


def safe_output(path):
    path = path.resolve()
    protected = {
        "phase1",
        "phase1.1",
        "phase1.2",
        "phase1.3",
        "phase1.4",
        "ballpoint",
        "smoke",
    }
    if any(
        p.parent.name == "runs" and p.name in protected for p in (path, *path.parents)
    ):
        raise ValueError("Phase 2 requires its own output folder")
    return path


def settings(path, override=None):
    path = Path(path).resolve()
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))["kanji"]
    index = path.parent / cfg["characters"]
    if digest(index) != cfg["characters_sha256"]:
        raise ValueError("Jōyō character list does not match the pinned source")
    repertoire = "".join(index.read_text(encoding="utf-8").split())
    if len(repertoire) != 2136 or len(set(repertoire)) != 2136:
        raise ValueError("The Jōyō index needs 2,136 distinct characters")
    p14 = load_settings(path.parent / cfg["source"])
    writers = tuple(cfg["external_writers"])
    if (
        set((*writers, cfg["primary"])) - p14.source.fonts.keys()
        or cfg["primary"] in writers
    ):
        raise ValueError("Invalid source font IDs")
    if (
        cfg["jobs"] < 1
        or not 0 <= cfg["confidence"] <= 1
        or min(cfg["validation_count"], cfg["test_count"]) < 1
    ):
        raise ValueError("Invalid preparation parameters")
    output = safe_output(Path(override) if override else path.parent / cfg["output"])
    return Plan(
        p14,
        output,
        repertoire,
        cfg["primary"],
        writers,
        cfg["extra_samples_per_writer"],
        cfg["validation_count"],
        cfg["test_count"],
        tuple(cfg["budgets"]),
        cfg["confidence"],
        cfg["seed"],
        cfg["jobs"],
    )


def read_pack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def write_pack(path, value):
    payload = json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    atomic_bytes(path, gzip.compress(payload, compresslevel=5, mtime=0))


def partitions(repertoire, seed, n_dev, n_test, reserved):
    reserved = [c for c in repertoire if c in reserved]
    if len(reserved) > n_test:
        raise ValueError("Too many reserved character examples")
    left = sorted(set(repertoire) - set(reserved))
    random = np.random.default_rng(seed)
    random.shuffle(left)
    n_open = n_test - len(reserved)
    return {
        "train": left[n_open + n_dev :],
        "validation": left[n_open : n_open + n_dev],
        "test": reserved + left[:n_open],
    }


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def match(points, anchors, axis, strength, tree):
    distance, indices = tree.query(points, k=min(len(anchors), 5))
    if indices.ndim == 3:
        tangent = unit(np.gradient(points, axis=1))
        agreement = np.abs(np.einsum("ntk,ntjk->ntj", tangent, axis[indices]))
        i = np.argmin(distance**2 + 2.2 * strength[indices] * (1 - agreement), axis=2)[
            ..., None
        ]
        distance = np.take_along_axis(distance, i, axis=2)[..., 0]
        indices = np.take_along_axis(indices, i, axis=2)[..., 0]
    return distance, anchors[indices]


def estimate(glyph, mask, clipped=False, *, trace=None):
    """Regularized symmetric centerline registration with six knots per stroke."""
    anchors = image_points(skeletonize(mask))
    if len(anchors) < 2:
        raise ValueError("The font mask has insufficient skeleton evidence")
    tree = cKDTree(anchors)
    neighbors = anchors[tree.query(anchors, k=min(9, len(anchors)))[1]]
    centered = neighbors - neighbors.mean(axis=1, keepdims=True)
    eigen, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", centered, centered))
    axes = vectors[:, :, 1]
    reliability = (eigen[:, 1] - eigen[:, 0]) / np.maximum(eigen.sum(axis=1), 1e-8)
    ts = np.linspace(0, 1, 21)
    points = np.array([evaluate(stroke.cubics, ts) for stroke in glyph.strokes])
    bounds = np.quantile(points.reshape(-1, 2), [0.02, 0.98], axis=0)
    target = np.quantile(anchors, [0.02, 0.98], axis=0)
    scale = np.clip(
        np.ptp(target, axis=0) / np.maximum(np.ptp(bounds, axis=0), 6), 0.73, 1.35
    )
    global_params = np.r_[
        target.mean(axis=0) - (bounds.mean(axis=0) - CELL / 2) * scale - CELL / 2,
        CELL * (scale - 1),
        0.0,
        0.0,
    ]
    design = global_design(points.reshape(-1, 2)).reshape(-1, 6)
    g_init = global_params.copy()
    for _ in range(7):
        global_xy = points + (design @ global_params).reshape(points.shape)
        distance, target_xy = match(global_xy, anchors, axes, reliability, tree)
        weight = (
            np.sqrt(np.minimum(1.0, 5 / np.maximum(distance, 1e-8))).ravel().repeat(2)
        )
        identity = np.eye(6) * 0.9
        global_params = lstsq(
            np.vstack((design * weight[:, None], identity)),
            np.r_[((target_xy - points).ravel() * weight), identity @ g_init],
        )[0]
        global_params = np.clip(global_params, -38, 38)
    global_xy = points + (design @ global_params).reshape(points.shape)
    basis = field_basis(ts)
    reg = np.vstack((np.eye(6) * 1.09, np.diff(np.eye(6), n=2, axis=0) * 1.80))
    local = np.zeros((len(points), 6, 2))
    for _ in range(7):
        xy = global_xy + basis @ local
        forward, target_xy = match(xy, anchors, axes, reliability, tree)
        reverse, inverse = cKDTree(xy.reshape(-1, 2)).query(anchors)
        fw = np.sqrt(np.minimum(1.0, 5 / np.maximum(forward, 1e-9)))
        rw = np.sqrt(
            0.66
            * len(xy.ravel())
            / 2
            / len(anchors)
            * np.minimum(1.0, 7 / np.maximum(reverse, 1e-9))
        )
        for i in range(len(local)):
            selected = inverse // len(ts) == i
            lookup = inverse[selected] % len(ts)
            a = np.vstack(
                (basis * fw[i, :, None], basis[lookup] * rw[selected, None], reg)
            )
            b = np.vstack(
                (
                    (target_xy[i] - global_xy[i]) * fw[i, :, None],
                    (anchors[selected] - global_xy[i, lookup]) * rw[selected, None],
                    np.zeros((len(reg), 2)),
                )
            )
            result = np.clip(lstsq(a, b, lapack_driver="gelsy")[0], -16, 16)
            local[i] += 0.77 * (result - local[i])
    curves = warp_glyph(glyph, global_params, local.reshape(len(local), -1))
    if trace is not None:
        t = np.linspace(0, 1, 81)
        raw = np.array([evaluate(stroke.cubics, t) for stroke in glyph.strokes])
        affine = raw + (global_design(raw.reshape(-1, 2)) @ global_params).reshape(raw.shape)
        field = affine + field_basis(t) @ local
        encoded = np.array([
            evaluate(curve, np.interp(t, breaks, np.linspace(0, 1, len(breaks))))
            for stroke, curve in zip(glyph.strokes, curves, strict=True)
            for breaks in [stroke_breaks(len(stroke.cubics))]
        ])
        locations = global_xy + basis @ local
        distance, target_xy = match(locations, anchors, axes, reliability, tree)
        trace.update({
            "affine": affine, "field": field, "encoded": encoded, "knots": locations,
            "matched_skeleton": target_xy, "match_distances": distance,
            "encoding_error": np.linalg.norm(field - encoded, axis=2).max(1),
        })
    fitted = np.concatenate(
        [evaluate(curve, np.linspace(0, 1, 41)) for curve in curves]
    )
    forward = tree.query(fitted)[0]
    reverse = cKDTree(fitted).query(anchors)[0]
    chamfer = 0.5 * (forward.mean() + reverse.mean())
    tail = np.quantile(reverse, 0.9)
    outside = np.mean(at_points(mask.astype(float), fitted) < 0.5)
    confidence = np.exp(-chamfer / 4.5 - tail / 23.0 - 0.5 * outside) * np.sqrt(
        np.mean(reverse <= 3)
    )
    if clipped:
        confidence *= 0.78
    return {
        "global": global_params.round(7).tolist(),
        "local": local.reshape(len(local), -1).round(7).tolist(),
        "confidence": float(confidence),
        "skeletal_chamfer": float(chamfer),
        "skeleton_to_path_p90": float(tail),
        "outside_ink": float(outside),
    }


_worker = None


def initialize(config):
    global _worker
    _worker = (Reference(config.reference), WriterFont(config), config.resolution)


def estimate_character(character):
    table, font, resolution = _worker
    if not font.has(character):
        return character, None, "missing_font_cmap"
    try:
        glyph = table.read(character)
        ink, clipped = font.mask(character, resolution)
        fit = estimate(glyph, ink, clipped)
    except ValueError as exc:
        return character, None, str(exc)
    fit["kind"] = "font_estimated"
    return character, fit, None


def prepare(plan):
    previous = plan.phase14.source.previous
    with Reference(previous.base.reference) as table:
        supported = [char for char in plan.repertoire if table.has(char)]
        missing = [c for c in plan.repertoire if not table.has(c)]
        source = table.source
    split = partitions(
        supported, plan.seed, plan.valid, plan.test, set(LETTER + EXAMPLES)
    )
    write_json(
        plan.output / "split.json",
        {
            "source": source,
            "characters": plan.repertoire,
            "missing_reference": missing,
            "seed": plan.seed,
            **split,
        },
    )
    rng = np.random.default_rng(plan.seed + 13)
    other_train = list(split["train"])
    rng.shuffle(other_train)
    for writer in (plan.primary, *plan.writers):
        info = plan.phase14.source.fonts[writer]
        path = verify_source(previous, info)
        config = replace(
            previous.base,
            font=path,
            preset="local",
            writer_id=writer,
            writer_info={
                key: info[key]
                for key in ("name", "source", "license", "license_url", "origin")
            },
            resolution=126,
        )
        selected = (
            split
            if writer == plan.primary
            else {
                "train": other_train[: plan.other_size - plan.valid - plan.test // 2],
                "validation": split["validation"],
                "test": split["test"][: plan.test // 2],
            }
        )
        font = WriterFont(config)
        for subset, group in selected.items():
            batch, failed = {}, {}
            with ProcessPoolExecutor(
                max_workers=plan.jobs, initializer=initialize, initargs=(config,)
            ) as pool:
                for char, fit, err in pool.map(estimate_character, group, chunksize=8):
                    if fit is not None:
                        batch[char] = fit
                    else:
                        failed[char] = err
            write_pack(
                plan.output / "teachers" / writer / f"{subset}.json.gz",
                {
                    "source": font.provenance,
                    "reference": source,
                    "split": subset,
                    "rows": batch,
                    "unavailable": failed,
                },
            )
            LOG.info(
                "%s %s: %d fitted, %d usable, %d missing",
                writer,
                subset,
                len(batch),
                sum(r["confidence"] >= plan.confidence for r in batch.values()),
                len(failed),
            )
