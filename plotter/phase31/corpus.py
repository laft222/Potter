"""Audit the Phase 3.0 source pages and preserve both transcription paths."""

import re
import tomllib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from ..data import KVG_HASH, Reference, digest, read_json, write_json
from ..phase2.data import read_pack
from ..phase24 import ocr
from ..phase30.corpus import Study as SourceStudy
from .metrics import affine, apply
from .ocr_audit import compare


class Study:
    def __init__(self, config="phase31.toml", *, output=None):
        self.path = Path(config).resolve()
        root = self.path.parent
        self.spec = tomllib.loads(self.path.read_text())["audit"]
        self.out = (Path(output) if output else root / self.spec["output"]).resolve()
        self.source = SourceStudy(root / self.spec["phase30"])
        runs = root / "runs"
        if self.out == runs or any(
            p.parent == runs and p.name != "phase3.1"
            for p in (self.out, *self.out.parents)
        ):
            raise ValueError("Phase 3.1 requires a separate output directory")
        if (
            self.source.out in (self.out, *self.out.parents)
            or self.out in self.source.out.parents
        ):
            raise ValueError("Phase 3.1 must preserve the source bundle")
        self.detector = root / self.spec["detector"]
        self.reference = self.source.base / self.source.spec["reference"]
        if digest(self.reference) != KVG_HASH:
            raise ValueError("Use the pinned KanjiVG data from phase30 prepare")
        self.manifest = read_json(self.source.out / "sources/manifest.json")
        self.archived = {
            r["sample"]: r
            for fold in read_pack(self.source.out / "query.json.gz").values()
            for r in fold
        }

    def known_pages(self):
        return sorted(self.manifest["pages"])


class Page:
    def __init__(self, study, page, *, recognition=True):
        if page not in study.known_pages() or not re.fullmatch(r"\d+", page):
            raise ValueError("原稿IDが不正です")
        self.id = page
        self.source = study.manifest["pages"][page]
        path = study.source.out / "sources" / f"{page}.jpg"
        if digest(path) != self.source["sha256"]:
            raise ValueError(f"Source image checksum changed for page {page}")
        self.path = path
        archived = study.source.out / "pages" / page
        self.analysis = read_json(archived / "ocr.json")
        self.original_rgb = Image.open(path).convert("RGB")
        self.original_gray = np.asarray(self.original_rgb.convert("L"))
        self.preparation = {}
        self.working, meta = ocr.prepare(path, trace=self.preparation)
        if (
            meta["working_from_original"]
            != self.analysis["preprocessing"]["working_from_original"]
        ):
            raise ValueError(f"Page frame changed since Phase 3.0 on page {page}")
        with Image.open(archived / "working.png") as earlier:
            if not np.array_equal(np.asarray(earlier), np.asarray(self.working)):
                raise ValueError(
                    f"Corrected page differs from Phase 3.0 on page {page}"
                )
        self.matrix = np.asarray(meta["working_from_original"])
        self.inverse = np.linalg.inv(self.matrix)
        self.threshold = {}
        self.clean = ocr.ink(self.working, trace=self.threshold)
        self.raw_clean = ocr.ink(self.original_rgb)
        if not recognition:
            return
        raw = self.recognize(study, archived / "working.png")
        self.ocr = compare(self.analysis, raw, self.clean)
        self.ocr_by_id = {
            row["region"]: row
            for row in self.ocr["alignment"]
            if row["region"] is not None
        }

    def recognize(self, study, working):
        if not study.spec["ocr"]:
            return None
        path = study.out / "ocr" / f"{self.id}.json"
        checks = {"working_sha256": digest(working), "revision": ocr.OCR_REVISION}
        if path.is_file():
            cached = read_json(path)
            if all(cached[k] == v for k, v in checks.items()):
                return cached["raw"]
        raw = ocr.run_ocr(self.working, study.detector)
        write_json(path, {**checks, "raw": raw})
        return raw

    def aligned_original(self, box):
        x0, y0, x1, y1 = box
        yy, xx = np.indices((y1 - y0, x1 - x0))
        positions = np.stack((xx + 0.5 + x0, yy + 0.5 + y0), axis=-1)
        coordinates = (apply(positions, self.inverse)[..., ::-1] - 0.5).transpose(
            2, 0, 1
        )
        gray = map_coordinates(self.original_gray, coordinates, order=1, cval=255)
        visible = map_coordinates(self.raw_clean, coordinates, order=0)
        return gray, visible

    def selection(self, study, reference, rejected):
        candidates = []
        added = 0
        for i, row in enumerate(self.analysis["regions"]):
            char = row["character"]
            if not reference.has(char):
                continue
            sample_id = f"jawild/{self.id}/{i}"
            category = None
            if sample_id in rejected:
                category = "prior_crop_rejection"
            elif sample_id in study.archived:
                category = "locked_phase30"
            elif "ぁ" <= char <= "ヿ" and added < study.spec["kana_per_page"]:
                category = "kana"
                added += 1
            if category:
                candidates.append((i, row, category))
        return candidates

    def crop_edge_fraction(self, box):
        x0, y0, x1, y1 = box
        size = max(1, int(self.clean[y0:y1, x0:x1].sum()))
        h, w = self.clean.shape
        squares = (
            (self.clean[y0:y1, x0] & self.clean[y0:y1, x0 - 1]) if x0 > 0 else [],
            (self.clean[y0:y1, x1 - 1] & self.clean[y0:y1, x1]) if x1 < w else [],
            (self.clean[y0, x0:x1] & self.clean[y0 - 1, x0:x1]) if y0 > 0 else [],
            (self.clean[y1 - 1, x0:x1] & self.clean[y1, x0:x1]) if y1 < h else [],
        )
        return float(sum(np.sum(side) for side in squares) / size)

    def glyph(self, study, char):
        with Reference(study.reference) as reference:
            if not reference.has(char):
                raise ValueError("KanjiVGに対象文字がありません")
            return reference.read(char)


def same_box(box):
    return affine([1, 1], [-box[0], -box[1]])
