"""Read published JaWildText polygons as an independent layout check."""

import json
from urllib.request import urlopen

import numpy as np
from PIL import Image

from ..data import atomic_bytes, digest, read_json, write_json
from ..phase24.ocr import ink, prepare, segment
from ..phase25.layout import page_observations

REVISION = "627ca7ea7c224ffe1accff8737991fc2240784fa"
ENDPOINT = (
    "https://datasets-server.huggingface.co/first-rows?"
    "dataset=llm-jp%2Fjawildtext&config=handwriting_ocr&split=train"
)
SELECTED = {"4", "6", "51", "77"}


def fetch(study):
    directory = study.output / "external" / "jawildtext"
    index = directory / "manifest.json"
    if index.is_file():
        return
    with urlopen(ENDPOINT, timeout=30) as r:
        rows = json.load(r)["rows"]
    selected = []
    for rec in rows:
        item = rec["row"]
        if item["image_id"] not in SELECTED:
            continue
        url = item["image"]["src"]
        if REVISION not in url:
            raise ValueError(
                "The JaWildText viewer no longer points to the locked revision"
            )
        path = directory / f"{item['image_id']}.jpg"
        with urlopen(url, timeout=45) as r:
            raw = r.read(18 * 1024 * 1024 + 1)
        if len(raw) > 18 * 1024 * 1024:
            raise ValueError("JaWildText image is larger than the inspection limit")
        atomic_bytes(path, raw)
        with Image.open(path) as check:
            if tuple(check.size) != (item["image"]["width"], item["image"]["height"]):
                raise ValueError(
                    "Polygon coordinates require the original image dimensions"
                )
        selected.append(
            {k: item[k] for k in ("image_id", "writer_id", "polygons", "tool")}
            | {"file": path.name, "sha256": digest(path)}
        )
    if {p["image_id"] for p in selected} != SELECTED:
        raise ValueError("The JaWildText viewer is missing locked inspection rows")
    write_json(
        index,
        {
            "license": "Apache-2.0",
            "revision": REVISION,
            "source": "https://huggingface.co/datasets/llm-jp/jawildtext",
            "purpose": "external evaluation only",
            "pages": selected,
        },
    )


def measure(study):
    folder = study.output / "external" / "jawildtext"
    if not (folder / "manifest.json").is_file():
        return []
    results = []
    for item in read_json(folder / "manifest.json")["pages"]:
        file = folder / item["file"]
        if digest(file) != item["sha256"]:
            raise ValueError("JaWildText image digest mismatch")
        image, prep = prepare(file)
        mask = ink(image)
        angle = np.asarray(prep["working_from_original"])
        directions = {p["direction"] for p in item["polygons"]}
        if len(directions) != 1 or not directions <= {"horizontal", "vertical"}:
            continue
        direction = next(iter(directions))
        vertical = direction == "vertical"
        regions = []
        for i, p in enumerate(item["polygons"]):
            polygon = np.asarray(p["polygon"])
            mapped = (np.c_[polygon, np.ones(len(polygon))] @ angle.T)[:, :2]
            lo = np.floor(mapped.min(0)).astype(int).clip(0)
            hi = np.minimum(image.size, np.ceil(mapped.max(0)).astype(int))
            box = [*map(int, lo), *map(int, hi)]
            boxes = segment(
                mask, box, p["text"].replace(" ", "").replace("　", ""), vertical
            )
            for b in boxes:
                if vertical:
                    x0, y0, x1, y1 = b["box"]
                    b["box"] = [y0, x0, y1, x1]
                regions.append({**b, "line": i})
        observations = page_observations(
            mask.T if vertical else mask, {"regions": regions}, []
        )
        results.append(
            {
                **{k: item[k] for k in ("image_id", "writer_id", "tool")},
                "direction": direction,
                "lines": len(item["polygons"]),
                **observations["measurements"],
            }
        )
    write_json(study.output / "external" / "layout-check.json", results)
    return results
