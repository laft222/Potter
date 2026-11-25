"""Recover the locked JaWildText query crops independently of model fitting."""

import json
import tomllib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

from ..data import (
    KVG_HASH,
    Reference,
    atomic_bytes,
    digest,
    fetch,
    read_json,
    write_json,
)
from ..phase2.data import read_pack, write_pack
from ..phase2.structure import FeatureStore
from ..phase26.external import ENDPOINT, REVISION
from ..phase28 import corpus as extraction
from ..phase29.corpus import Study as PreviousStudy


class Catalog:
    """KanjiVG canonical starting curves for the checkpoint-independent replay."""

    def __init__(self, path, repertoire):
        self.model_hash = digest(path)
        if self.model_hash != KVG_HASH:
            raise ValueError(
                "Use the pinned KanjiVG archive from plotter phase30 prepare"
            )
        self.plan = SimpleNamespace(repertoire=repertoire)
        with Reference(path) as reference:
            self.glyphs = {c: reference.read(c) for c in repertoire}
        self.features = FeatureStore(self.glyphs)
        self.punctuation = frozenset()

    def canonical(self, char):
        return [s.cubics for s in self.glyphs[char].strokes], 1.0, "kanjivg"


class Study:
    def __init__(self, path="phase30.toml"):
        path = Path(path).resolve()
        self.path = path
        config = tomllib.loads(path.read_text())
        self.spec = config["study"]
        self.hashes = config["jawild_sha256"]
        self.base = path.parent
        self.out = (self.base / self.spec["output"]).resolve()
        self.previous = (self.base / self.spec["phase29"]).resolve()
        legacy = self.base / "runs"
        if self.out in (
            self.previous,
            *self.previous.parents,
        ) or self.out.is_relative_to(self.previous):
            raise ValueError("Choose an output directory separate from Phase 2.9")
        if self.out == legacy or any(
            p.parent == legacy and p.name != "phase3.0"
            for p in (self.out, *self.out.parents)
        ):
            raise ValueError("Use runs/phase3.0 or a separate output location")
        if self.spec["canonical"] not in {"reference", "legacy"}:
            raise ValueError("Choose canonical = reference or legacy")
        self.split = read_json(self.previous / "split.json")["samples"]

    @cached_property
    def catalog(self):
        repertoire = tuple(
            r["character"] for r in read_csv(self.previous / "joyo-audit.csv")
        )
        return Catalog(self.base / self.spec["reference"], repertoire)

    @cached_property
    def legacy(self):
        return PreviousStudy(self.base / "phase29.toml", self.previous)

    def generator(self):
        return self.catalog

    def declared_queries(self):
        return {
            fold: [r for r in self.split[fold] if r["sample"].startswith("jawild/")]
            for fold in ("validation", "test")
        }


def read_csv(path):
    import csv

    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def query_sources(study):
    path = study.out / "sources/manifest.json"
    pages = {
        row["page"]: (fold, row["writer"])
        for fold, rows in study.declared_queries().items()
        for row in rows
    }
    if set(pages) != set(study.hashes):
        raise ValueError("Query page set does not match the pinned source hashes")
    records = None
    if path.is_file():
        source = read_json(path)
        if source["revision"] == REVISION and set(source["pages"]) == set(pages):
            records = source["pages"]
    if records is None or any(not (path.parent / f"{p}.jpg").is_file() for p in pages):
        with urlopen(ENDPOINT, timeout=45) as response:
            items = json.load(response)["rows"]
        selected = {r["row"]["image_id"]: r["row"] for r in items}
        records = {}
        for page, (fold, writer) in pages.items():
            row = selected[page]
            url = row["image"]["src"]
            if (
                REVISION not in url.split("?")[0]
                or f"jawild_{row['writer_id']}" != writer
            ):
                raise ValueError(f"Source revision or writer changed for page {page}")
            image = path.parent / f"{page}.jpg"
            if not image.is_file():
                with urlopen(url, timeout=60) as response:
                    content = response.read(18 * 1024**2 + 1)
                if len(content) > 18 * 1024**2:
                    raise ValueError("Query image exceeds size limit")
                atomic_bytes(image, content)
            records[page] = {
                "role": fold,
                "writer": writer,
                "sha256": study.hashes[page],
                "polygons": row["polygons"],
            }
        write_json(
            path, {"revision": REVISION, "license": "Apache-2.0", "pages": records}
        )
    for page, (fold, writer) in pages.items():
        if (
            records[page]["role"],
            records[page]["writer"],
            records[page]["sha256"],
        ) != (fold, writer, study.hashes[page]) or digest(
            path.parent / f"{page}.jpg"
        ) != study.hashes[page]:
            raise ValueError(f"Query source changed for page {page}")
    return records


def _extract_init(config):
    extraction._ACTIVE = Study(config)


def restore_joyo_index(study):
    # A fresh clone has the identical character order in the Phase 2.9 audit.
    with (study.base / "phase2.toml").open("rb") as stream:
        config = tomllib.load(stream)["kanji"]
    path = study.base / config["characters"]
    if path.is_file():
        return
    characters = read_csv(study.previous / "joyo-audit.csv")
    data = ("".join(r["character"] for r in characters) + "\n").encode()
    if sha256(data).hexdigest() != config["characters_sha256"]:
        raise ValueError("Phase 2.9 roster does not match the original Jōyō index")
    atomic_bytes(path, data)


def prepare(study, workers):
    restore_joyo_index(study)
    fetch(study.base / study.spec["reference"])
    pages = query_sources(study)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_extract_init, initargs=(study.path,)
    ) as pool:
        for page, fold, count in pool.map(extraction.extract, sorted(pages.items())):
            print(page, fold, count, flush=True)
    recovered = {}
    for page in pages:
        for r in read_pack(study.out / "pages" / page / "teachers.json.gz"):
            if r["image_sha256"] != study.hashes[page]:
                raise ValueError(
                    f"Cached extraction for page {page} uses a different image"
                )
            recovered[r["sample"]] = r
    query = {}
    for fold, declared in study.declared_queries().items():
        query[fold] = []
        for expected in declared:
            r = recovered.get(expected["sample"])
            keys = ("sample", "character", "writer", "license")
            if not r or any(r[k] != expected[k] for k in keys):
                raise ValueError(
                    f"Cannot recover the locked {fold} crop {expected['sample']}"
                )
            query[fold].append(
                {**r, "direction": pages[r["source_page"]]["polygons"][0]["direction"]}
            )
    write_pack(study.out / "query.json.gz", query)


def audit_split(split, population, support, queries):
    """Fail closed on IDs, writer partitions, page hashes and adaptation characters."""
    expected_roles = {
        "fit": population,
        **queries,
        **{
            f"{fold}_support": [
                r
                for r in support
                if r["writer"] in {x["writer"] for x in queries[fold]}
            ]
            for fold in queries
        },
    }
    assigned_support = 0
    seen, pages, hashes = set(), {}, {}
    validation_chars = {r["character"] for r in split["validation"]}
    test_chars = {r["character"] for r in split["test"]}
    if validation_chars & test_chars:
        raise ValueError("Validation and test share a query character")
    query_chars = validation_chars | test_chars
    for role, rows in expected_roles.items():
        if not rows:
            raise ValueError(f"Empty partition: {role}")
        declared = {r["sample"]: r for r in split[role]}
        ids = set()
        for row in rows:
            sample = row["sample"]
            e = declared.get(sample)
            if (
                sample in seen
                or sample in ids
                or not e
                or (e["writer"], e["character"], e["page"], e["license"])
                != (row["writer"], row["character"], row["source_page"], row["license"])
            ):
                raise ValueError(f"Unexpected or duplicate sample: {sample}")
            ids.add(sample)
            source = (sample.split("/", 1)[0], row["source_page"])
            if pages.setdefault(source, role) != role:
                raise ValueError(f"Page occurs in multiple partitions: {source}")
            checksum = row.get("image_sha256")
            if checksum and hashes.setdefault(checksum, role) != role:
                raise ValueError("Duplicate image content across partitions")
        seen.update(ids)
        if (
            role in {"fit", "validation_support", "test_support"}
            and ids != declared.keys()
        ):
            raise ValueError(f"Incomplete {role} partition")
        if role.endswith("_support"):
            assigned_support += len(rows)
            if {r["character"] for r in rows} & query_chars:
                raise ValueError("Adaptation includes a query character")
    if assigned_support != len(support):
        raise ValueError("A support writer is outside the declared query fold")
    writers = [
        {r["writer"] for r in expected_roles[k]} for k in ("fit", "validation", "test")
    ]
    if len(set.union(*writers)) != sum(map(len, writers)):
        raise ValueError("A writer crosses fit, validation or test")


def by_writer(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["writer"]].append(row)
    return result
