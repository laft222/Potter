"""Freeze image, writer, and character splits before fitting any geometry."""

import json
import tomllib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

from ..data import atomic_bytes, digest, read_json, write_json
from ..phase2.data import read_pack, write_pack
from ..phase22.service import Studio
from ..phase24.estimate import derive
from ..phase24.ocr import box_original, ink, normalize, prepare, segment
from ..phase26.external import ENDPOINT, REVISION
from ..phase27.training import corpus_records

DEFAULT = Path("phase28.toml")


class Study:
    def __init__(self, config=DEFAULT, output=None):
        self.file = Path(config).resolve()
        self.base = self.file.parent
        self.spec = tomllib.loads(self.file.read_text())["study"]
        self.runs = self.base / "runs"
        self.out = (
            Path(output).resolve()
            if output
            else (self.base / self.spec["output"]).resolve()
        )
        if self.out == self.runs or any(
            p.parent == self.runs and p.name != "phase2.8"
            for p in (self.out, *self.out.parents)
        ):
            raise ValueError("Choose a Phase 2.8 result directory")
        self.studio = Studio(self.base / self.spec["settings"], self.out)
        self.gen = None

    def generator(self):
        if self.gen is None:
            self.gen = self.studio.generator("klee")
        return self.gen


def manifest(study):
    root = study.out / "sources"
    file = root / "manifest.json"
    if file.is_file():
        return read_json(file)
    requested = {
        k: role
        for role in ("fit", "validation", "test")
        for k in study.spec[f"{role}_pages"]
    }
    with urlopen(ENDPOINT, timeout=45) as response:
        candidates = json.load(response)["rows"]
    pages = {}
    for e in candidates:
        x = e["row"]
        key = x["image_id"]
        if key not in requested:
            continue
        link = x["image"]["src"]
        if REVISION not in link:
            raise ValueError("Unexpected JaWildText revision")
        path = root / f"{key}.jpg"
        if not path.is_file():
            with urlopen(link, timeout=60) as response:
                raw = response.read(18 * 1024**2 + 1)
            if len(raw) > 18 * 1024**2:
                raise ValueError("Source image exceeds limit")
            atomic_bytes(path, raw)
        with Image.open(path) as img:
            if img.size != (x["image"]["width"], x["image"]["height"]):
                raise ValueError("Page dimensions do not match annotations")
        pages[key] = {
            "role": requested[key],
            "writer": f"jawild_{x['writer_id']}",
            "tool": x["tool"],
            "sha256": digest(path),
            "polygons": x["polygons"],
        }
    if pages.keys() != requested.keys():
        raise ValueError("A locked page is missing")
    assignments = {}
    for page in pages.values():
        if assignments.setdefault(page["writer"], page["role"]) != page["role"]:
            raise ValueError("Writer appears in multiple splits")
    result = {
        "source": "https://huggingface.co/datasets/llm-jp/jawildtext",
        "revision": REVISION,
        "license": "Apache-2.0",
        "purpose": "local reconstruction and disjoint-writer geometry evaluation, not the official OCR score",
        "pages": pages,
    }
    write_json(file, result)
    return result


def crop_review():
    return read_json(Path(__file__).with_name("resources") / "crop-review.json")


_ACTIVE = None


def init(config, output):
    global _ACTIVE
    _ACTIVE = Study(config, output)


def extract(item):
    page_id, src = item
    study = _ACTIVE
    folder = study.out / "pages" / page_id
    target = folder / "teachers.json.gz"
    if target.is_file():
        return page_id, src["role"], len(read_pack(target))
    original = study.out / "sources" / f"{page_id}.jpg"
    if digest(original) != src["sha256"]:
        raise ValueError("Source image checksum changed")
    image, pre = prepare(original)
    mask = ink(image)
    matrix = np.asarray(pre["working_from_original"])
    vertical = src["polygons"][0]["direction"] == "vertical"
    order = 1 if vertical else 0
    boxes = []
    for line in src["polygons"]:
        raw = np.asarray(line["polygon"])
        xy = (np.c_[raw, np.ones(len(raw))] @ matrix.T)[:, :2]
        lo = np.maximum(0, np.floor(xy.min(0)).astype(int))
        hi = np.minimum(image.size, np.ceil(xy.max(0)).astype(int))
        box = [*map(int, lo), *map(int, hi)]
        boxes.append((box, normalize(line["text"])))
    boxes.sort(key=lambda a: -a[0][0] if order else a[0][1])
    region = []
    for index, (box, txt) in enumerate(boxes):
        for r in segment(mask, box, txt, vertical):
            x0, y0, x1, y1 = r["box"]
            if x1 > x0 and y1 > y0:
                region.append(
                    {
                        **r,
                        "line": index,
                        "original_polygon": box_original(r["box"], pre),
                    }
                )
    analysis = {
        "labels": "published_line_transcript",
        "preprocessing": pre,
        "regions": region,
        "lines": [{"box": b, "text": t} for b, t in boxes],
        "orientation": "vertical" if vertical else "horizontal",
        "text": "\n".join(t for _, t in boxes),
    }
    folder.mkdir(parents=True, exist_ok=True)
    image.save(folder / "working.png")
    write_json(folder / "ocr.json", analysis)
    gen = study.generator()
    rows = derive(image, analysis, gen)
    allowed = set(gen.plan.repertoire)
    for row in rows:
        row["review_pass"] = (
            row["character"] in allowed
            and row["state"] == "accepted"
            and row.get("confidence", 0.0) >= 0.35
            and row["segmentation_confidence"] >= 0.48
        )
    accepted = corpus_records(folder, rows, src["writer"])
    for row in accepted:
        row["sample"] = f"jawild/{page_id}/{row['index']}"
        row["source_page"] = page_id
        row["image_sha256"] = src["sha256"]
        row["source_kind"] = "handwritten_document"
        row["license"] = "Apache-2.0"
    write_pack(target, accepted)
    return page_id, src["role"], len(accepted)


def collect(study, workers):
    record = manifest(study)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=init,
        initargs=(study.file, study.out),
    ) as pool:
        for r in pool.map(extract, record["pages"].items()):
            print(r, flush=True)


def read_sources(study):
    manifest_data = manifest(study)
    out = {role: [] for role in ("fit", "validation", "test")}
    for key, entry in manifest_data["pages"].items():
        out[entry["role"]].extend(
            read_pack(study.out / "pages" / key / "teachers.json.gz")
        )
    paper = read_json(study.runs / "phase2.7" / "teachers.json")
    accepted = read_json(study.runs / "phase2.7" / "crop-audit.json")["decisions"]
    audited = {
        (w, int(i)): v["character"]
        for scope in accepted.values()
        for w, regions in scope.items()
        for i, v in regions.items()
        if v["accepted"]
    }
    for writer, item in paper.items():
        for r in item["records"]:
            if r["character"] not in study.generator().plan.repertoire:
                continue
            if item["role"] == "fit" and r["confidence"] < 0.36:
                continue
            if (
                item["role"] == "test"
                and audited.get((writer, r["index"])) != r["character"]
            ):
                continue
            row = {
                **r,
                "source_kind": "handwritten_document",
                "license": "CC BY-NC 4.0",
                "sample": f"ingcrowd/{writer}/{r['index']}",
                "source_page": writer,
            }
            out[item["role"]].append(row)
    return out
