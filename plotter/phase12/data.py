"""Pinned font sources and import of ordered pen samples for writer adaptation."""

import logging
import re
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from ..data import (
    KANA,
    Reference,
    WriterFont,
    atomic_bytes,
    config_from,
    digest,
    download,
    read_json,
    write_json,
)
from ..export import write_png
from ..stroke_data import geometry_fit, read_target_curves
from ..stroke_metrics import compare_curves
from .curves import encode_pairs, warp_glyph
from .estimation import estimates

LOG = logging.getLogger(__name__)
DATA_VERSION = 1
ESTIMATED = "font_estimated"
OBSERVED = "observed_pen"


@dataclass(frozen=True)
class Settings:
    location: Path
    base: object
    output: Path
    seed: int
    jobs: int
    minimum_confidence: float
    writers: tuple
    observations: tuple
    evaluation_writers: tuple
    final_writers: tuple
    budgets: tuple
    deployment_writer: str
    deployment_budget: int


def settings_from(path, output=None):
    path = Path(path).resolve()
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    plan = cfg["experiment"]
    base = config_from(path.parent / plan["base"])
    base = replace(base, resolution=int(plan["resolution"]), fit_iterations=int(plan["iterations"]))
    root = (Path(output) if output else path.parent / plan["output"]).resolve()
    expected = path.parent / "runs"
    if any(root.is_relative_to(expected / legacy) for legacy in ("phase1", "phase1.1", "ballpoint", "smoke")):
        raise ValueError("Phase 1.2 needs its own output directory")
    writers = tuple(cfg.get("writers", ()))
    observations = tuple(cfg.get("observed", ()))
    ids = [w["id"] for w in (*writers, *observations)]
    writer_ids = tuple(plan["evaluation_writers"])
    final_writers = tuple(plan["final_writers"])
    budgets = tuple(sorted(set(map(int, plan["adaptation_budgets"]))))
    if (len(ids) != len(set(ids)) or not all(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", w) for w in ids)
            or set(writer_ids) - set(ids) or set(final_writers) - set(writer_ids)
            or len(set(writer_ids) - set(final_writers)) < 2 or not final_writers
            or plan["deployment_writer"] not in final_writers):
        raise ValueError("Invalid or duplicate writer identifiers")
    minimum = float(plan["min_confidence"])
    jobs, seed, budget = int(plan["jobs"]), int(plan["seed"]), int(plan["deployment_budget"])
    if jobs < 1 or seed < 0 or not 0 <= minimum <= 1 or not budgets or budgets[0] < 0 or budget not in budgets:
        raise ValueError("Invalid Phase 1.2 experiment settings")
    if not 96 <= base.resolution <= 512 or not 4 <= base.fit_iterations <= 100:
        raise ValueError("Invalid Phase 1.2 resolution or iteration count")
    return Settings(path.parent, base, root, seed, jobs, minimum, writers, observations, writer_ids, final_writers, budgets,
                    plan["deployment_writer"], budget)


def verify_source(settings, writer):
    path = settings.location / writer["font"]
    if not path.exists():
        if "download" not in writer:
            raise ValueError(f"Acquire the original font before fitting {writer['id']}: {path}")
        atomic_bytes(path, download(writer["download"], writer["sha256"], 30*1024**2))
    if digest(path) != writer["sha256"]:
        raise ValueError(f"Writer font checksum mismatch: {path}")
    if writer.get("license_file"):
        notice = settings.location / writer["license_file"]
        if not notice.exists():
            atomic_bytes(notice, download(writer["license_url"], writer["license_sha256"], 64*1024))
        if digest(notice) != writer["license_sha256"]:
            raise ValueError(f"License notice checksum mismatch: {notice}")
    return path


def kana_glyphs(reference):
    return {c: reference.read(c) for c in KANA if reference.has(c)}


_estimation_worker = None


def _init_worker(base, history):
    global _estimation_worker
    _estimation_worker = (Reference(base.reference), WriterFont(base), base, history)


def _estimate_character(character):
    reference, font, base, history = _estimation_worker
    glyph = reference.read(character)
    mask, clipped = font.mask(character, base.resolution)
    old = history.get(character)
    coarse = None
    if old and old["status"] != "failed":
        fit = geometry_fit(old, glyph)
        coarse = (read_target_curves(old, glyph), fit.global_params, fit.local_params, fit.confidence)
    sample = estimates(glyph, mask, base.fit_iterations, clipped=clipped, coarse=coarse)
    sample.update({"character": character, "sample_id": f"U+{ord(character):04X}",
                   "kind": ESTIMATED})
    return sample, mask


def font_profiles(settings, writer, characters, *, images=None, allow_blank=True):
    font = verify_source(settings, writer) if "sha256" in writer else Path(writer["font"]).resolve()
    info = {k: writer[k] for k in ("name", "source", "license", "license_url", "origin") if k in writer}
    actual_hash = digest(font)
    source = {**info, "sha256": actual_hash, "writer_id": writer["id"], "kind": ESTIMATED}
    history = {}
    if writer.get("phase11_targets"):
        for subset in ("train", "heldout"):
            old = read_json(settings.location / writer["phase11_targets"] / f"{subset}.json")
            if old["writer"]["sha256"] != actual_hash:
                raise ValueError(f"Phase 1.1 targets belong to a different font: {writer['id']}")
            history.update(old["records"])
    base = replace(settings.base, font=font, preset="local", writer_id=writer["id"],
                   writer_info={k: v for k, v in info.items() if k != "name"},
                   font_em=float(writer.get("em", settings.base.font_em)),
                   baseline=float(writer.get("baseline", settings.base.baseline)))
    font_reader = WriterFont(base)
    available = [c for c in characters if font_reader.has(c)]
    skipped = [{"character": c, "reason": "missing_or_empty_glyph"} for c in characters if not font_reader.has(c)]
    if skipped and not allow_blank:
        summary = "".join(record["character"] for record in skipped)
        raise ValueError(f"Font has no usable requested glyph for {summary}")

    def collect(results):
        records = []
        for sample, mask in results:
            sample["writer"] = writer["id"]
            records.append(sample)
            if images is not None:
                write_png(images / f"{sample['sample_id']}.png", Image.fromarray((~mask).astype(np.uint8)*255))
        return records

    if settings.jobs > 1 and len(available) > 2:
        with ProcessPoolExecutor(max_workers=settings.jobs, initializer=_init_worker, initargs=(base, history)) as pool:
            records = collect(pool.map(_estimate_character, available))
    else:
        _init_worker(base, history)
        try:
            records = collect(map(_estimate_character, available))
        finally:
            _estimation_worker[0].close()
    return source, records, skipped


def prepare_fonts(settings):
    with Reference(settings.base.reference) as reference:
        glyphs = kana_glyphs(reference)
        attribution = reference.source
    samples, sources, skipped = [], {}, {}
    for writer in settings.writers:
        writer_id = writer["id"]
        source, found, missing = font_profiles(settings, writer, glyphs, images=settings.output / "outlines" / writer_id)
        sources[writer_id] = source
        samples.extend(found)
        skipped[writer_id] = missing
        LOG.info("%s: %d kana fits, %d below training confidence, %d missing", writer_id, len(found),
                 sum(v["confidence"] < settings.minimum_confidence for v in found), len(missing))
        write_json(settings.output / "teachers" / f"{writer_id}.json", {"source": source, "records": found,
                                                                       "skipped": missing})
    for writer in settings.observations:
        writer_id = writer["id"]
        source, found = observed_samples(settings.location / writer["file"], glyphs)
        if writer_id != source["writer_id"]:
            raise ValueError(f"Observed writer ID in the file differs from the configured ID {writer_id}")
        sources[writer_id] = source
        samples.extend(found)
        skipped[writer_id] = []
        write_json(settings.output / "teachers" / f"{writer_id}.json", {"source": source, "records": found,
                                                                       "skipped": []})
    data = {"schema_version": DATA_VERSION, "reference": attribution, "sources": sources, "samples": samples,
            "skipped": skipped, "estimator": "spline-icp-with-tangent-and-multistart-v1"}
    write_json(settings.output / "dataset.json", data)
    return data


def polyline_cubics(coordinates):
    points = np.asarray(coordinates, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Each observed stroke needs at least two finite XY coordinates")
    if np.any((points < 0) | (points > 109)):
        raise ValueError("Observed XY coordinates must belong to the 109-unit writing cell")
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-7]]
    if len(points) < 2:
        raise ValueError("An observed stroke must have nonzero length")
    a, b = points[:-1], points[1:]
    return np.stack((a, a+(b-a)/3, a+2*(b-a)/3, b), axis=1)


def observed_samples(path, glyphs):
    raw = read_json(path)
    if raw.get("schema_version") != 1 or raw.get("coordinate_system") != "kanjivg_109_top_left":
        raise ValueError("Unsupported observed-trajectory format or writing cell")
    writer = raw["writer_id"]
    if not isinstance(writer, str) or not writer:
        raise ValueError("Observed input must identify one writer")
    provenance = raw["provenance"]
    for key in ("source", "license", "measurement"):
        if not isinstance(provenance.get(key), str) or not provenance[key].strip():
            raise ValueError(f"Observed input needs provenance.{key}")
    seen, records = set(), []
    for record in raw["records"]:
        char, sample_id = record["character"], record["sample_id"]
        if char not in glyphs or not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError("Observed input requires supported glyphs and unique sample IDs")
        seen.add(sample_id)
        curves = [polyline_cubics(line) for line in record["strokes"]]
        glyph = glyphs[char]
        global_params, local = encode_pairs(glyph, curves)
        scores = compare_curves(warp_glyph(glyph, global_params, local), curves)[0]
        records.append({
            "writer": writer, "character": char, "sample_id": sample_id,
            "kind": OBSERVED, "confidence": 1., "global": global_params.tolist(), "local": local.tolist(),
            "curves": [curve.tolist() for curve in curves], "projection_chamfer": scores["stroke_chamfer"],
        })
    if not records:
        raise ValueError("No observed samples were provided")
    return {**provenance, "writer_id": writer, "kind": OBSERVED, "sha256": digest(path)}, records


def usable(samples, threshold):
    return [sample for sample in samples if sample["confidence"] >= threshold]
