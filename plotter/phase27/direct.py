"""Condition upstream SDT on genuine scan crops and retain its pen-state outputs."""

import os
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

from ..data import digest, read_json, write_json
from ..phase23.geometry import decode
from ..phase23.sdt import CHECKPOINT_SHA, COMMIT, SDT, condition_image


def scan_crop(photo, row):
    image = photo.crop(tuple(row["box"])).convert("L")
    image.thumbnail((56, 56), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (64, 64), 255)
    canvas.paste(image, ((64 - image.width) // 2, (64 - image.height) // 2))
    return np.array(canvas, dtype=np.float32) / 255.0


def paper_folder(study, writer):
    n = int(writer[-3:])
    root = (
        study.runs / ("phase2.4" if n <= 12 else "phase2.6")
        if n <= 36
        else study.output
    )
    return root / "pages" / writer


def supports(study, records, scope, mode):
    # Similar support budgets for each conditioning input. Keep all query characters out by caller.
    take = {}
    grouped = {}
    for r in sorted(records, key=lambda x: (-x["confidence"], x["writer"], x["index"])):
        grouped.setdefault(r["writer"], []).append(r)
    writer_order = sorted(grouped, key=lambda w: (-len(grouped[w]), w))[:4]
    for writer in writer_order:
        limit = 16 if len(writer_order) == 1 else 4
        chars = set()
        for row in grouped[writer]:
            char = row["character"]
            if char in chars:
                continue
            take[writer, row["index"]] = row
            chars.add(char)
            if len(chars) == limit:
                break
    images = []
    for row in take.values():
        if mode == "scan":
            folder = (
                study.output / "tablet" / "6"
                if scope == "tablet"
                else paper_folder(study, row["writer"])
            )
            with Image.open(folder / "working.png") as pic:
                images.append(scan_crop(pic, row))
        else:
            images.append(condition_image([np.asarray(v) for v in row["curves"]]))
    if not images:
        raise ValueError("No reliable SDT support image")
    return images, [[r["writer"], r["character"], r["index"]] for r in take.values()]


class Direct:
    def __init__(self, study, composer, records, protocol):
        self.study = study
        self.composer = composer
        self.records = records
        self.protocol = protocol
        self.lock = Lock()
        self.engine = None

    def checkpoint(self):
        roots = [
            Path(os.environ["PLOTTER_SDT_HOME"])
            if "PLOTTER_SDT_HOME" in os.environ
            else Path("/tmp/plotter-sdt"),
            self.study.output / "dependencies" / "sdt",
        ]
        for root in roots:
            if (root / "japanese.pth").is_file() and (root / f"SDT-{COMMIT}").is_dir():
                return root
        raise ValueError("SDT checkpoint is unavailable; run plotter phase27 fetch-sdt")

    def generate(self, chars, conditioning="scan"):
        chars = tuple(sorted(set(chars)))
        out = self.study.output / "sdt" / f"{self.protocol}-{conditioning}.json"
        all_values = {}
        with self.lock:
            images, used = supports(
                self.study, self.records, self.protocol, conditioning
            )
            if out.is_file():
                previous = read_json(out)
                if (
                    previous["supports"] == used
                    and previous["model_sha256"] == CHECKPOINT_SHA
                    and previous["teachers"]
                    == digest(self.study.output / "teachers.json")
                ):
                    all_values = previous["characters"]
            missing = [c for c in chars if c not in all_values]
            if missing and self.engine is None:
                p = self.checkpoint()
                self.engine = SDT(p / f"SDT-{COMMIT}", p / "japanese.pth", threads=2)
            for start in range(0, len(missing), 12):
                selection = missing[start : start + 12]
                outputs = self.engine.generate(images, selection)
                for c, tokens in zip(selection, outputs, strict=True):
                    ref = [s.cubics for s in self.composer.glyphs[c].strokes]
                    value, info = decode(tokens, ref)
                    all_values[c] = {
                        "tokens": tokens,
                        "curves": [p.tolist() for p in value],
                        "adaptation": info,
                    }
                print(
                    f"SDT {self.protocol}/{conditioning} {start + len(selection)}/{len(missing)}",
                    flush=True,
                )
            if missing:
                write_json(
                    out,
                    {
                        "model_sha256": CHECKPOINT_SHA,
                        "supports": used,
                        "teachers": digest(self.study.output / "teachers.json"),
                        "characters": all_values,
                    },
                )
        return {c: all_values[c] for c in chars}
