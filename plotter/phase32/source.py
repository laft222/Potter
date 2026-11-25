"""Pinned OCR assets and writer-disjoint page partitions."""

import json
import os
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ..data import digest, read_json, write_json
from ..phase24.ocr import OCR_REVISION, normalize
from ..phase31.corpus import Study as Audit

VERSION = "2.0.0"
WEIGHTS = {
    "det-weights": (
        "deim-s-1024x1024-261124.onnx",
        "f9a41c8453dd687f370bee199fd6d47ecf583cc14f1d839a0b416db39b356e8c",
    ),
    "rec-weights30": (
        "parseq-ndl-24x256-30-tiny-499epoch-261124.onnx",
        "063ec5b3201bce79d56c3ad73b5726cf76ec6a82f42e11a89466ae683755296c",
    ),
    "rec-weights50": (
        "parseq-ndl-24x384-50-tiny-278epoch-261124.onnx",
        "d3dd9e7733aeff5c9f50687c7da6e8d01915a0bf07cfbefe1d9ac58241c61471",
    ),
    "rec-weights": (
        "parseq-ndl-24x768-100-tiny-153epoch-261124.onnx",
        "06462b0dbd5b0b8508545c8c3d485cf20dbf4ffa652fe145e69c9e7457080602",
    ),
}


class Study:
    def __init__(self, path="phase32.toml", *, output=None):
        self.path = Path(path).resolve()
        self.spec = tomllib.loads(self.path.read_text())["study"]
        base = self.path.parent
        self.out = (Path(output) if output else base / self.spec["output"]).resolve()
        runs = base / "runs"
        if self.out == runs or any(
            p.parent == runs and p.name != "phase3.2"
            for p in (self.out, *self.out.parents)
        ):
            raise ValueError("Choose a Phase 3.2 output directory")
        self.audit = Audit(base / self.spec["phase31"])
        for protected in (
            self.audit.out,
            self.audit.source.out,
            self.audit.source.previous,
        ):
            if (
                self.out in (protected, *protected.parents)
                or protected in self.out.parents
            ):
                raise ValueError("Keep previous experiments separate")
        self.folds = {
            name: list(self.spec[f"{name}_pages"]) for name in ("validation", "test")
        }
        if (
            set(self.folds["validation"]) & set(self.folds["test"])
            or sorted(p for group in self.folds.values() for p in group)
            != self.audit.known_pages()
        ):
            raise ValueError("Validation and test must partition the source pages")
        authors = [
            {self.audit.manifest["pages"][p]["writer"] for p in pages}
            for pages in self.folds.values()
        ]
        if authors[0] & authors[1]:
            raise ValueError("A writer crosses validation and test")
        self.held_authors = set.union(*authors)
        self.src = self.audit.detector / "src"
        self.weights = {
            flag: self.src / "model" / name for flag, (name, _) in WEIGHTS.items()
        }
        self.model_hashes = {flag: digest(path) for flag, path in self.weights.items()}
        if any(
            self.model_hashes[flag] != checksum
            for flag, (_, checksum) in WEIGHTS.items()
        ):
            raise ValueError("NDLOCR-Lite ONNX checksum mismatch")

    def training_lines(self):
        manifest = read_json(self.audit.source.previous / "extra/sources/manifest.json")
        if manifest["revision"] != self.audit.manifest["revision"]:
            raise ValueError("Source revisions differ")
        result, pages = [], []
        held = {
            normalize(r["text"])
            for p in self.audit.manifest["pages"].values()
            for r in p["polygons"]
        }
        for k, p in sorted(manifest["pages"].items()):
            if p["role"] != "fit":
                continue
            if k in self.audit.known_pages() or p["writer"] in self.held_authors:
                continue
            pages.append(k)
            result.extend(
                text
                for row in p["polygons"]
                if (text := normalize(row["text"])) and text not in held
            )
        if not result:
            raise ValueError("No writer-disjoint N-gram training text remains")
        return result, pages


def run_ocr_pair(study):
    if version("ndlocr-lite") != VERSION:
        raise ValueError("Install the NDLOCR-Lite 2.0.0 wheel for mode B")
    sources = {
        p: study.audit.source.out / "pages" / p / "working.png"
        for p in study.audit.known_pages()
    }
    signature = {
        "source_revision": OCR_REVISION,
        "wheel_version": VERSION,
        "onnx": study.model_hashes,
        "images": {name: digest(path) for name, path in sources.items()},
    }
    path = study.out / "ocr-pair.json"
    if path.is_file():
        record = read_json(path)
        if record["signature"] == signature:
            return record
    modes = {
        "A": [str(study.src / "ocr.py")],
        "B": ["-c", "from cli import main; main()"],
    }
    results = {}
    with TemporaryDirectory(prefix="plotter-phase32-") as tmp:
        home = Path(tmp)
        inputs = home / "images"
        inputs.mkdir()
        for key, source in sources.items():
            (inputs / f"{key}.png").symlink_to(source)
        for key, entry in modes.items():
            output = home / key
            command = [
                sys.executable,
                *entry,
                "--sourcedir",
                str(inputs),
                "--output",
                str(output),
                "--device",
                "cpu",
                "--json-only",
            ]
            for name, target in study.weights.items():
                command.extend([f"--{name}", str(target)])
            command.extend(["--rec-classes", str(study.src / "config/NDLmoji.yaml")])
            start = perf_counter()
            process = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=600,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            )
            if process.returncode:
                raise RuntimeError(f"NDLOCR-Lite {key}: {process.stderr[-2300:]}")
            pages = {}
            for page in sources:
                raw = json.loads((output / f"{page}.json").read_text())
                raw.get("imginfo", {}).pop("img_path", None)
                pages[page] = raw
            results[key] = {"seconds": perf_counter() - start, "pages": pages}
            print(f"OCR {key}: {results[key]['seconds']:.2f}s", flush=True)
    record = {"signature": signature, "modes": results}
    write_json(path, record)
    return record
