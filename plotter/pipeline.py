"""Leakage-safe orchestration of preparation, outline fitting and learning."""

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from itertools import repeat
from typing import NamedTuple
from xml.etree.ElementTree import ParseError

from .data import KANA, Reference, WriterFont, characters, split_characters
from .fitting import Fit, OutlineFit
from .model import fit_model

LOG = logging.getLogger(__name__)
VERSION = 1


def log_progress(source):
    total = 0
    for total, row in enumerate(source, 1):
        char, record = row
        fit = record.get("fit")
        if fit is None:
            LOG.warning("%s alignment failed: %s", char, record["error"])
        elif record["status"] == "excluded":
            LOG.warning("%s excluded at confidence %.3f: %s", char, fit["confidence"], fit["warnings"])
        if total % 10 == 0:
            LOG.info("Aligned %d training glyphs", total)
        yield row
    LOG.info("Finished alignment for %d training glyphs", total)


def inspect_sources(config, require_font=True):
    with Reference(config.reference) as reference:
        writer = WriterFont(config) if require_font else None
        coverage = {}
        for name, lo, hi in (("hiragana", 0x3040, 0x30a0), ("katakana", 0x30a0, 0x3100)):
            supported = [c for c in KANA if lo <= ord(c) < hi]
            reference_chars = [c for c in supported if reference.has(c)]
            writer_chars = [c for c in supported if writer and writer.has(c)]
            joint = [c for c in reference_chars if c in writer_chars]
            coverage[name] = {
                "reference": "".join(reference_chars), "writer": "".join(writer_chars),
                "paired": "".join(joint),
                "missing_pairs": "".join(c for c in supported if c not in joint),
            }
        return {"reference": reference.source, "writer": writer.provenance if writer else None,
                "coverage": coverage}


def prepare(config):
    with Reference(config.reference) as reference:
        font = WriterFont(config)
        requested = characters(KANA if config.characters == "kana" else config.characters)
        skipped, ref_hashes = {}, {}
        for c in requested:
            if ord(c) in font.empty_codes:
                skipped[c] = "writer_empty_outline"
            elif not font.has(c):
                skipped[c] = "writer_cmap_missing"
            elif not reference.has(c):
                skipped[c] = "reference_missing"
            else:
                try:
                    ref_hashes[c] = reference.read(c).source["glyph_sha256"]
                except (ValueError, KeyError, ParseError) as error:
                    skipped[c] = f"invalid_reference: {error}"
        eligible = tuple(ref_hashes)
        train, heldout = split_characters(eligible, characters(config.holdout),
                                         config.holdout_fraction, config.seed, font.cmap)
        settings = {
            key: value for key, value in asdict(config).items()
            if key in ("resolution", "fit_iterations", "min_confidence", "font_em", "baseline",
                       "seed", "holdout_fraction")
        }
        result = {
            "schema_version": VERSION, "kind": "plotter-split",
            "reference": reference.source, "writer": font.provenance,
            "train": list(train), "heldout": list(heldout), "requested": list(requested),
            "skipped": skipped, "reference_glyph_sha256": ref_hashes, "settings": settings,
        }
    fingerprint = json.dumps(result, ensure_ascii=False, sort_keys=True).encode()
    result["split_id"] = sha256(fingerprint).hexdigest()
    LOG.info("Prepared %d training and %d held-out glyphs, %d unavailable",
             len(train), len(heldout), len(skipped))
    return result


def check_manifest(manifest, reference, config=None, font=None):
    if manifest.get("schema_version") != VERSION or manifest.get("kind") != "plotter-split":
        raise ValueError("Unsupported plotter split manifest")
    expected = {key: value for key, value in manifest.items() if key != "split_id"}
    fingerprint = json.dumps(expected, ensure_ascii=False, sort_keys=True).encode()
    if sha256(fingerprint).hexdigest() != manifest["split_id"]:
        raise ValueError("Split fingerprint mismatch")
    if set(manifest["train"]) & set(manifest["heldout"]):
        raise ValueError("Training and held-out glyphs must be disjoint")
    for character, expected_hash in manifest["reference_glyph_sha256"].items():
        if reference.read(character).source["glyph_sha256"] != expected_hash:
            raise ValueError(f"Reference changed since preparation: {character}")
    if font and font.checksum != manifest["writer"]["sha256"]:
        raise ValueError("Writer font checksum differs from split manifest")
    if config:
        for name in ("resolution", "fit_iterations", "min_confidence", "font_em", "baseline"):
            if getattr(config, name) != manifest["settings"][name]:
                raise ValueError(f"{name} changed since preparation. Create a new split and model.")


class WorkerData(NamedTuple):
    reference: Reference
    font: WriterFont
    config: object


_worker_data = None


def init_worker(config):
    global _worker_data
    _worker_data = WorkerData(Reference(config.reference), WriterFont(config), config)


def align_character(reference, font, config, character):
    glyph = reference.read(character)
    mask, clipped = font.mask(character, config.resolution)
    return OutlineFit(glyph, mask).run(config.fit_iterations, config.min_confidence, clipped)


def run_alignment(character, worker=None):
    if worker is None:
        worker = _worker_data
    try:
        fit = align_character(*worker, character)
        status = "accepted" if fit.confidence >= worker.config.min_confidence else "excluded"
        return character, {"status": status, "fit": fit.to_dict()}
    except (ValueError, ArithmeticError) as error:
        return character, {"status": "failed", "error": str(error)}


def fit_training(config, manifest):
    with Reference(config.reference) as reference:
        font = WriterFont(config)
        check_manifest(manifest, reference, config, font)
        work = manifest["train"]
        if config.jobs == 1:
            args = WorkerData(reference, font, config)
            records = dict(log_progress(map(run_alignment, work, repeat(args))))
        else:
            with ProcessPoolExecutor(max_workers=config.jobs, initializer=init_worker,
                                     initargs=(config,)) as pool:
                records = dict(log_progress(pool.map(run_alignment, work)))
    return {"schema_version": VERSION, "kind": "plotter-alignments",
            "split_id": manifest["split_id"], "records": records}


def load_training_examples(config, manifest, aligned):
    with Reference(config.reference) as reference:
        check_manifest(manifest, reference, config)
        if (aligned.get("schema_version") != VERSION or aligned.get("kind") != "plotter-alignments"
                or aligned.get("split_id") != manifest["split_id"]):
            raise ValueError("Alignments do not belong to this split")
        records = aligned["records"]
        if set(records) != set(manifest["train"]):
            raise ValueError("Alignment keys must match the declared training split exactly")
        examples = {}
        for character in manifest["train"]:
            record = records[character]
            if record["status"] == "accepted":
                examples[character] = (reference.read(character), Fit.from_dict(record["fit"]))
        return examples


def train(config, manifest, aligned, statistics_only=False):
    examples = load_training_examples(config, manifest, aligned)
    return fit_model(examples, manifest, statistics_only)
