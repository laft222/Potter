"""Collect new handwriting pages without changing the frozen Phase 2.8 inputs."""

import tomllib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from ..data import read_json
from ..phase2.data import read_pack
from ..phase22.service import Studio
from ..phase28 import corpus
from ..phase28.model import acceptable

PAGE_ROLES = ("population", "validation_support", "test_support", "test")


class Study:
    def __init__(self, config="phase29.toml", output=None):
        self.file = Path(config).resolve()
        self.base = self.file.parent
        self.spec = tomllib.loads(self.file.read_text())["study"]
        self.runs = self.base / "runs"
        self.out = Path(output or self.base / self.spec["output"]).resolve()
        if self.out == self.runs or any(
            p.parent == self.runs and p.name != "phase2.9"
            for p in (self.out, *self.out.parents)
        ):
            raise ValueError("Choose a Phase 2.9 result directory")
        self.previous = self.runs / "phase2.8"
        self.studio = Studio(self.base / self.spec["settings"], self.out)
        self.gen = None

    def generator(self):
        if self.gen is None:
            self.gen = self.studio.generator("klee")
        return self.gen

    def role_pages(self):
        pages = {}
        old = read_json(self.previous / "sources/manifest.json")["pages"]
        for role in PAGE_ROLES:
            for page in self.spec[f"{role}_pages"]:
                if page in old or page in pages:
                    raise ValueError(f"Page {page} overlaps another source partition")
                pages[page] = role
        return pages


class Extraction(Study):
    def __init__(self, config, output):
        super().__init__(config, output)
        self.spec = {
            **self.spec,
            "fit_pages": list(self.role_pages()),
            "validation_pages": [],
            "test_pages": [],
        }
        self.out = self.out / "extra"


def init(config, output):
    corpus._ACTIVE = Extraction(config, output)


def prepare(study, workers):
    manifest = corpus.manifest(Extraction(study.file, study.out))
    expected = study.role_pages()
    if manifest["pages"].keys() != expected.keys():
        raise ValueError("Existing manifest uses a different collection protocol")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=init,
        initargs=(study.file, study.out),
    ) as pool:
        for page, _, count in pool.map(corpus.extract, manifest["pages"].items()):
            print(page, expected[page], count, flush=True)


def partitions(study):
    old = read_json(study.previous / "split.json")
    base = read_pack(study.previous / "fit.json.gz")
    old_query = read_pack(study.previous / "test.json.gz")
    bad = set(corpus.crop_review()["rejected"])
    reviewed_old = [r for r in old_query if r["sample"] not in bad]
    held = set(old["held_characters"])
    val_ids = {r["id"] for r in old["samples"]["validation"]}
    old_validation = [
        r
        for r in corpus.read_sources(
            corpus.Study(study.base / "phase28.toml", study.previous)
        )["validation"]
        if r["sample"] in val_ids
    ]
    extra = {key: [] for key in PAGE_ROLES}
    validation_chars = {r["character"] for r in old_validation}
    for page, role in study.role_pages().items():
        rows = read_pack(study.out / "extra" / "pages" / page / "teachers.json.gz")
        extra[role].extend(r for r in rows if acceptable(r))
    population = base + [r for r in extra["population"] if r["character"] not in held]
    known = {r["character"] for r in population}
    review = read_json(Path(__file__).with_name("resources") / "crop-review.json")
    audited = set(review["reviewed"]) - set(review["rejected"])
    new_test = [
        {
            **r,
            "character_status": "seen" if r["character"] in known else "unseen",
            "review": "visual_crop_check",
        }
        for r in extra["test"]
        if r["character"] not in validation_chars and r["sample"] in audited
    ]
    test = reviewed_old + new_test
    # Use only non-query characters to adapt, even on a different source page.
    test_chars = {r["character"] for r in test}
    support = {
        "validation": [
            r
            for r in extra["validation_support"]
            if r["character"] not in validation_chars | test_chars
        ],
        "test": [
            r
            for r in extra["test_support"]
            if r["character"] not in validation_chars | test_chars
        ],
    }
    wanted = ("fit", "validation", "test")
    rows = dict(zip(wanted, (population, old_validation, test), strict=True))
    sets = [{r["writer"] for r in rows[key]} for key in wanted]
    if any(sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Population, validation and test writers overlap")
    for key, values in support.items():
        if {r["writer"] for r in values} - {r["writer"] for r in rows[key]}:
            raise ValueError(
                "Adaptation writer must match the declared query partition"
            )
        if {r["source_page"] for r in values} & {r["source_page"] for r in rows[key]}:
            raise ValueError("Adaptation must use separate pages")
    return rows, support, extra, held, len(base)
