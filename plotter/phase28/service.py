"""Render the new kanji engine using the established Phase 2.7 document pipeline."""

from base64 import b64encode
from functools import cached_property
from io import BytesIO

import numpy as np
from PIL import Image

from ..data import read_json
from ..geometry import arc_samples
from ..phase24.service import factor
from ..phase25.common import SMALL, clean
from ..phase25.service import Composer, rotate
from ..phase26.service import wrap
from ..phase27.corpus import Study as PriorStudy
from ..phase27.layout import metrics, place
from ..phase27.service import Workshop, grid, sequence
from ..phase27.shape import centered
from . import METHODS
from .inference import Engine
from .tree import shape_boxes


class Documents(Engine):
    phase = "phase28"
    methods = METHODS

    def request_settings(self, payload):
        return {}

    @cached_property
    def composer(self):
        return Composer(
            self.study.studio,
            self.study.runs / "phase2.5",
            self.study.runs / "phase2.4",
        )

    @cached_property
    def legacy(self):
        root = self.study.runs / "phase2.7"
        return Workshop(PriorStudy(self.study.base / "phase27.toml", root))

    @cached_property
    def layout(self):
        return read_json(self.study.runs / "phase2.7" / "model.json")["layout"]["seen"]

    def render(self, payload):
        text = payload.get("text", "")
        if not isinstance(text, str) or not 1 <= len(text) <= 220:
            raise ValueError("Enter 1 to 220 characters")
        text = clean(text)
        method = payload.get("method", "auto")
        if method not in self.methods:
            raise ValueError(f"Unknown Phase 2.{self.phase[-1]} method")
        settings = self.request_settings(payload)
        direction = payload.get("direction", "horizontal")
        if direction not in ("horizontal", "vertical"):
            raise ValueError("Invalid writing direction")
        seed = payload.get("seed", self.study.spec["seed"])
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Invalid seed")
        columns = payload.get("columns", 16 if direction == "vertical" else 24)
        if type(columns) is not int or not 1 <= columns <= 40:
            raise ValueError("Columns must be 1 to 40")
        writer = payload.get("writer")
        if writer is not None and writer not in self.library.writer_pose:
            raise ValueError("Unknown trained writer")
        variation = factor(payload.get("variation", 0.0), 3.0)
        content = wrap(text, columns) if payload.get("reflow", True) else text
        entries = sequence(content, columns)
        chars = {c for c, _, _ in entries}
        if not chars or chars - self.composer.glyphs.keys():
            raise ValueError(
                "Unsupported characters: "
                + "".join(sorted(chars - self.composer.glyphs.keys()))
            )
        shapes = []
        rows = []
        for char, _, _ in entries:
            if char in self.gen.plan.repertoire:
                curves, record = self.glyph(char, method, writer, **settings)
                reported = {"route": self.phase, "hierarchy": record}
            else:
                prior = self.legacy
                curves, aux = prior.glyph(char, "auto", prior.scope("seen"))
                reported = {**aux, "compatibility": "phase27"}
            p = centered(curves)
            if direction == "vertical" and char in "ー「」『』()":
                p = [rotate(v) for v in p]
            shapes.append(p)
            rows.append(reported)
        if variation:
            shapes = Workshop.vary(self, shapes, entries, seed, variation)
        if payload.get("layout", True):
            references = {
                c: metrics([s.cubics for s in self.composer.glyphs[c].strokes])
                for c in chars
            }
            curves, spacing = place(
                shapes, entries, references, self.layout, seed, variation, direction
            )
            if direction == "vertical":
                curves = [
                    [p + [17.0, 0.0] for p in q] if c in SMALL or c in "、。" else q
                    for (c, _, _), q in zip(entries, curves, strict=True)
                ]
        else:
            curves, spacing = grid(shapes, entries, direction), []
        metadata = {
            "variation": variation,
            "seed": seed,
            "method": method,
            "budget": self.budget,
            "writer": writer,
            "source": "scan-inferred handwriting; research use",
            "model_sha256": self.sha,
            "spacing": spacing,
            "writing_direction": direction,
        }
        doc = Workshop.document(
            self, text, entries, curves, rows, seed, direction, metadata
        )
        doc[self.phase] = doc.pop("phase27")
        doc[self.phase].update({k: v for k, v in settings.items() if v is not None})
        doc["strength"] = variation
        doc["writer_provenance"] = {
            "name": writer or "pooled handwriting",
            "kind": "handwriting_image_inferred",
            "usage": "noncommercial research where IngCrowd is involved",
        }
        for glyph, row in zip(doc["glyphs"], rows, strict=True):
            if "hierarchy" in row:
                glyph[self.phase] = glyph.pop("phase27")["hierarchy"]
                glyph["training_status"] = (
                    "seen"
                    if glyph["character"] in self.trained_characters
                    else "unseen"
                )
        return doc

    def donor_page(self, row):
        if row["sample"].startswith("jawild/"):
            return self.study.out / "pages" / row["source_page"]
        n = int(row["writer"][-3:])
        src = "phase2.4" if n <= 12 else "phase2.6" if n <= 36 else "phase2.7"
        return self.study.runs / src / "pages" / row["source_page"]

    def sample(self, key):
        if not isinstance(key, str):
            raise TypeError("Choose a fitted sample")
        row = next((r for r in self.records if r["sample"] == key), None)
        if row is None:
            raise ValueError("No fitted sample")
        page = self.donor_page(row)
        target = BytesIO()
        with Image.open(page / "working.png") as photo:
            crop = photo.crop(row["box"])
            crop.thumbnail((360, 360))
            crop.save(target, "PNG")
        return {
            "image": "data:image/png;base64,"
            + b64encode(target.getvalue()).decode("ascii"),
            "writer": row["writer"],
            "character": row["character"],
            "confidence": row["confidence"],
            "license": row["license"],
            "sample": key,
            "original_polygon": row["original_polygon"],
        }

    def inspect(self, char, method, writer=None, settings=None):
        if (
            not isinstance(char, str)
            or len(char) != 1
            or char not in self.gen.plan.repertoire
        ):
            raise ValueError("Choose one Jōyō kanji")
        doc = self.render(
            {
                "text": char,
                "method": method,
                "writer": writer,
                "layout": False,
                **(settings or {}),
            }
        )
        baseline = self.render(
            {"text": char, "method": "a", "writer": writer, "layout": False}
        )
        structure = self.structure(char)
        actual = [
            np.asarray(s["curve_parameters"]["segments"])
            for s in doc["glyphs"][0]["strokes"]
        ]
        boxes = shape_boxes(structure["nodes"], [arc_samples(p, 25) for p in actual])
        samples = {}
        sources = {r["sample"]: r for r in self.records}
        tracing = doc["glyphs"][0][self.phase].get("routes", {})
        planned = doc["glyphs"][0][self.phase].get("planned_boxes")
        ordered = []
        for i, node in enumerate(structure["nodes"]):
            route = tracing.get(node.key, {})
            origin = route.get("sample")
            source = sources.get(origin)
            if source and origin not in samples:
                samples[origin] = {
                    k: source.get(k)
                    for k in (
                        "writer",
                        "character",
                        "source_page",
                        "confidence",
                        "license",
                        "original_polygon",
                        "box",
                    )
                }
            ordered.append(
                {
                    "id": i,
                    "parent": node.parent,
                    "depth": node.depth,
                    "kind": node.kind,
                    "key": node.key,
                    "element": node.element,
                    "role": structure["roles"][i],
                    "stroke_indexes": list(node.indexes),
                    "observations": self.library.has(node),
                    "box": boxes[i].tolist(),
                    "reference_box": structure["boxes"][i].tolist(),
                    "planned_box": planned[i] if planned else None,
                    "provenance": route,
                }
            )
        return {
            "baseline": baseline,
            "document": doc,
            "nodes": ordered,
            "samples": samples,
            "structure": structure["structure"],
            "coverage": self.coverage(char)[0],
        }
