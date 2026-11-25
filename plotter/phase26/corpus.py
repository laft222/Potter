"""Provenance-pinned raw scans and quality-filtered Phase 2.4 supervision."""

import json
import tomllib
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from ..data import atomic_bytes, digest, download, read_json, write_json
from ..phase22.service import Studio
from ..phase24.estimate import derive
from ..phase24.ocr import analyze

DEFAULT = Path("phase26.toml")


class Study:
    def __init__(self, config=DEFAULT, output=None):
        self.file = Path(config).resolve()
        self.base = self.file.parent
        self.spec = tomllib.loads(self.file.read_text())["study"]
        self.output = (
            Path(output).resolve()
            if output
            else (self.base / self.spec["output"]).resolve()
        )
        runs = self.base / "runs"
        if self.output == runs or any(
            p.parent == runs and p.name != "phase2.6"
            for p in (self.output, *self.output.parents)
        ):
            raise ValueError("Choose a fresh Phase 2.6 output directory")
        self.phase24 = self.base / self.spec["phase24"]
        self.phase25 = self.base / self.spec["phase25"]
        previous = tomllib.loads((self.base / "phase24.toml").read_text())
        self.dataset = {k: v for k, v in previous["dataset"].items() if k != "files"}
        self.detector = self.base / previous["study"]["detector"]
        self.prompt = previous["study"]["prompt"]
        self.studio = Studio(self.base / self.spec["phase21"], self.output)


def prepare(study, workers):
    import multiprocessing

    train, test = study.spec["fit_writers"], study.spec["test_writers"]
    manifest = study.output / "sources" / "manifest.json"
    if not manifest.is_file():
        name = study.dataset["source"].split("/datasets/", 1)[1]
        revision = study.dataset["revision"]
        url = f"https://huggingface.co/api/datasets/{name}/tree/{revision}/images"
        with urlopen(url, timeout=30) as response:
            listing = json.load(response)
        items = {}
        hosted = {row["path"]: row for row in listing}
        for role, indexes in (("fit", train), ("test", test)):
            for i in indexes:
                image = f"handwriting_{i:03d}"
                item = hosted[f"images/{image}.jpg"]
                items[image] = {
                    "role": role,
                    "sha256": item["lfs"]["oid"],
                    "url": f"{study.dataset['source']}/resolve/{revision}/{item['path']}",
                }
        write_json(manifest, {**study.dataset, "images": items})
    items = read_json(manifest)["images"]
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize_worker,
        initargs=(study.file, study.output),
    ) as pool:
        for result in pool.map(prepare_page, items.items()):
            print(result, flush=True)


_WORKER = None


def initialize_worker(config, output):
    global _WORKER
    _WORKER = Study(config, output)


def matching_indices(meta):
    texts = [r["text"] for r in meta["lines"]]
    matched = set()
    for line, expected in enumerate(meta["text"].splitlines()):
        if line >= len(texts):
            continue
        sequence = SequenceMatcher(None, texts[line], expected, autojunk=False)
        for match in sequence.get_matching_blocks():
            matched.update((line, n) for n in range(match.b, match.b + match.size))
    return matched


def prepare_page(task):
    writer, item = task
    study = _WORKER
    source = study.output / "sources" / f"{writer}.jpg"
    if not source.is_file():
        atomic_bytes(source, download(item["url"], item["sha256"], 5 * 1024 * 1024))
    if digest(source) != item["sha256"]:
        raise ValueError(f"Image digest mismatch: {writer}")
    folder = study.output / "pages" / writer
    folder.mkdir(parents=True, exist_ok=True)
    meta_path, image_path = folder / "ocr.json", folder / "working.png"
    try:
        if meta_path.is_file() and image_path.is_file():
            meta = read_json(meta_path)
        else:
            _, meta = analyze(
                source,
                study.detector,
                transcript=study.prompt,
                corrected_path=image_path,
            )
            meta["source"] = {**study.dataset, **item, "writer_id": writer}
            write_json(meta_path, meta)
    except (OSError, ValueError) as exc:
        write_json(folder / "failure.json", {"source": item, "error": str(exc)})
        return writer, str(exc)
    table = folder / "strokes.json"
    if not table.is_file():
        with Image.open(image_path) as image:
            rows = derive(image, meta, _WORKER.studio.generator("klee"))
        candidates = matching_indices(meta)
        positions = {}
        for row in rows:
            line = row["line"]
            i = positions.get(line, 0)
            positions[line] = i + 1
            row["ocr_agrees"] = (line, i) in candidates
            row["review_pass"] = (
                row["state"] == "accepted"
                and row["ocr_agrees"]
                and row.get("confidence", 0.0) >= 0.30
                and row["segmentation_confidence"] >= 0.45
            )
        write_json(table, rows)
    rows = read_json(table)
    return writer, item["role"], len(rows), sum(r["review_pass"] for r in rows)
