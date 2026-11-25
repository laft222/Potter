"""Assemble locked real scans and retain original pixel coordinates."""

import json
import tomllib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

from ..data import atomic_bytes, digest, read_json, write_json
from ..geometry import CELL
from ..phase13.letter import curve_bounds
from ..phase22.service import Studio
from ..phase24.estimate import RESOLUTION, derive
from ..phase24.ocr import box_original, ink, normalize, segment
from ..phase24.ocr import prepare as prepare_image
from ..phase26 import corpus as phase26
from ..phase26.external import ENDPOINT, REVISION

DEFAULT = Path("phase27.toml")
TABLET = {"6": "support", "25": "query", "62": "vertical_check"}


class Study:
    def __init__(self, config=DEFAULT, output=None):
        self.file = Path(config).resolve()
        self.base = self.file.parent
        self.spec = tomllib.loads(self.file.read_text())["study"]
        self.output = (
            Path(output).resolve() if output else self.base / self.spec["output"]
        )
        self.runs = self.base / "runs"
        if self.output == self.runs or any(
            p.parent == self.runs and p.name != "phase2.7"
            for p in (self.output, *self.output.parents)
        ):
            raise ValueError("Choose a separate Phase 2.7 output directory")
        older = tomllib.loads((self.base / "phase24.toml").read_text())
        self.dataset = {k: v for k, v in older["dataset"].items() if k != "files"}
        self.prompt = older["study"]["prompt"]
        self.detector = self.base / older["study"]["detector"]
        self.studio = Studio(self.base / self.spec["settings"], self.output)


def office_worker(config, output):
    phase26._WORKER = Study(config, output)


def collect(study, workers=3):
    manifest = study.output / "sources" / "manifest.json"
    if not manifest.is_file():
        source = study.dataset["source"]
        revision = study.dataset["revision"]
        repo = source.split("/datasets/")[1]
        with urlopen(
            f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/images",
            timeout=30,
        ) as r:
            listing = {Path(x["path"]).stem: x for x in json.load(r)}
        pages = {}
        for role in ("fit", "test"):
            for number in study.spec[f"{role}_writers"]:
                key = f"handwriting_{number:03}"
                item = listing[key]
                pages[key] = {
                    "role": role,
                    "sha256": item["lfs"]["oid"],
                    "url": f"{source}/resolve/{revision}/{item['path']}",
                }
        write_json(manifest, {**study.dataset, "images": pages})
    office = read_json(manifest)["images"]
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=office_worker,
        initargs=(study.file, study.output),
    ) as pool:
        for outcome in pool.map(phase26.prepare_page, office.items()):
            print(outcome, flush=True)
    tablet(study)


def tablet(study):
    root = study.output / "tablet"
    index = root / "manifest.json"
    if index.is_file():
        source = read_json(index)["images"]
    else:
        with urlopen(ENDPOINT, timeout=30) as r:
            table = json.load(r)["rows"]
        source = {}
        for example in table:
            item = example["row"]
            page = item["image_id"]
            if page not in TABLET:
                continue
            if (
                item["writer_id"] != 2
                or item["tool"] != "tablet"
                or REVISION not in item["image"]["src"]
            ):
                raise ValueError(
                    "JaWildText selection differs from its locked revision"
                )
            file = root / f"{page}.jpg"
            with urlopen(item["image"]["src"], timeout=60) as r:
                raw = r.read(18 * 1024**2 + 1)
            if len(raw) > 18 * 1024**2:
                raise ValueError("JaWildText image is too large")
            atomic_bytes(file, raw)
            with Image.open(file) as im:
                if im.size != (item["image"]["width"], item["image"]["height"]):
                    raise ValueError("Image doesn't match annotation frame")
            source[page] = {
                "role": TABLET[page],
                "writer_id": "jawild_2",
                "sha256": digest(file),
                "polygons": item["polygons"],
                "tool": item["tool"],
            }
        if set(source) != TABLET.keys():
            raise ValueError("Missing locked JaWildText rows")
        write_json(
            index,
            {
                "source": "https://huggingface.co/datasets/llm-jp/jawildtext",
                "revision": REVISION,
                "license": "Apache-2.0",
                "purpose": "within-writer in-context evaluation only",
                "images": source,
            },
        )
    gen = study.studio.generator("klee")
    for page, item in source.items():
        target = root / page
        if (target / "strokes.json").is_file():
            continue
        file = root / f"{page}.jpg"
        if digest(file) != item["sha256"]:
            raise ValueError("JaWildText source hash changed")
        image, prep = prepare_image(file)
        mask = ink(image)
        transform = np.asarray(prep["working_from_original"])
        vertical = item["polygons"][0]["direction"] == "vertical"
        lines = []
        regions = []
        for i, poly in enumerate(item["polygons"]):
            points = np.asarray(poly["polygon"])
            mapped = (np.c_[points, np.ones(len(points))] @ transform.T)[:, :2]
            lo = np.floor(mapped.min(0)).astype(int).clip(0)
            hi = np.minimum(image.size, np.ceil(mapped.max(0)).astype(int))
            box = [*map(int, lo), *map(int, hi)]
            text = normalize(poly["text"])
            lines.append({"box": box, "text": text})
            for row in segment(mask, box, text, vertical):
                regions.append(
                    {
                        **row,
                        "line": i,
                        "original_polygon": box_original(row["box"], prep),
                    }
                )
        analysis = {
            "source": {k: v for k, v in item.items() if k != "polygons"},
            "labels": "published_line_transcript",
            "preprocessing": prep,
            "lines": lines,
            "regions": regions,
            "orientation": "vertical" if vertical else "horizontal",
            "text": "\n".join(x["text"] for x in lines),
        }
        target.mkdir(parents=True, exist_ok=True)
        image.save(target / "working.png")
        write_json(target / "ocr.json", analysis)
        records = derive(image, analysis, gen)
        for row in records:
            row["review_pass"] = (
                row["state"] == "accepted"
                and row.get("confidence", 0.0) >= 0.32
                and row["segmentation_confidence"] >= 0.45
            )
        write_json(target / "strokes.json", records)
        print(
            "JaWildText",
            page,
            item["role"],
            sum(r["review_pass"] for r in records),
            flush=True,
        )


def frame(row):
    """Map from the exact normalized_ink frame to corrected page pixel coordinates."""
    start = np.array(row["box"][:2])
    extent = np.array(row["box"][2:]) - start
    reference = [np.asarray(p) for p in row["reference"]]
    box = curve_bounds(reference)
    scale = min(88.0, np.ptp(box, axis=0).max()) / max(extent)
    size = np.maximum(1, np.round(extent * scale / CELL * RESOLUTION).astype(int))
    center = np.clip(box.mean(0), 17, 92) / CELL * RESOLUTION
    left = np.clip(np.round(center - size / 2).astype(int), 1, RESOLUTION - size - 1)
    return extent / size * (RESOLUTION / CELL), start - left * extent / size


def landmarks(mask, row):
    x0, y0, x1, y1 = row["box"]
    raster = mask[y0:y1, x0:x1]
    if not raster.any():
        return None
    points = np.argwhere(raster)[:, ::-1]
    lo = points.min(0)
    hi = points.max(0) + 1
    # Stroke density and internal white space are measured before glyph normalization.
    height, width = int(hi[1] - lo[1]), int(hi[0] - lo[0])
    skeleton = skeletonize(raster)
    shape = np.argwhere(skeleton)[:, ::-1] + [x0 + 0.5, y0 + 0.5]
    return {
        "ink_box": np.stack((lo + [x0, y0], hi + [x0, y0])),
        "density": float(raster.sum() / max(1, height * width)),
        "ink_amount": int(raster.sum()),
        "points": shape,
    }


def pages(study):
    for path, first, last in (
        (study.runs / "phase2.4" / "pages", 1, 12),
        (study.runs / "phase2.6" / "pages", 13, 36),
        (study.output / "pages", 37, 48),
    ):
        for n in range(first, last + 1):
            fol = path / f"handwriting_{n:03}"
            if not (fol / "strokes.json").is_file():
                continue
            meta = read_json(fol / "ocr.json")
            rows = read_json(fol / "strokes.json")
            for row in rows:
                row.setdefault(
                    "review_pass",
                    row["state"] == "accepted"
                    and row.get("confidence", 0.0) >= 0.32
                    and row["segmentation_confidence"] >= 0.49,
                )
            yield fol.name, fol, meta, rows
