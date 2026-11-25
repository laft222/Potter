"""Local handwriting-learning service and profile-based stroke generation."""

import base64
import unicodedata
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from ..data import digest
from ..geometry import glyph_transform
from ..phase13.letter import curve_bounds
from .estimate import derive
from .model import METHODS, StyleEngine, family
from .ocr import OCR_HOME, analyze


def image_bytes(value):
    if not isinstance(value, str) or len(value) > 12_000_000:
        raise ValueError("Images up to 8 MB are supported")
    try:
        return base64.b64decode(value, validate=True)
    except ValueError as e:
        raise ValueError("Invalid image encoding") from e


def png64(im):
    buf = BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def factor(value, maximum=1.0):
    value = float(value)
    if not 0 <= value <= maximum:
        raise ValueError(f"Control must be between 0 and {maximum}")
    return value


class ImageStudio:
    def __init__(self, studio, detector=OCR_HOME):
        self.studio = studio
        self.detector = detector
        self.gen = studio.generator("klee")
        self.model = StyleEngine(self.gen)

    def read(self, payload):
        filename = payload.get("name", "upload.jpg")
        writer = payload.get("writer_id", "uploaded_writer")
        if (
            not isinstance(filename, str)
            or not isinstance(writer, str)
            or len(writer) > 80
        ):
            raise ValueError("Invalid source name or writer ID")
        raw = image_bytes(payload.get("image"))
        with NamedTemporaryFile(suffix=".png") as f:
            f.write(raw)
            f.flush()
            img, meta = analyze(
                f.name, self.detector, transcript=payload.get("transcript") or None
            )
            meta["source"] = {
                "writer_id": writer,
                "name": Path(filename).name,
                "image_sha256": digest(f.name),
                "source": "locally supplied image",
                "license": str(payload.get("license") or "provided by user")[:300],
            }
        return {"analysis": meta, "working_png": png64(img)}

    def learn(self, payload):
        meta = payload["analysis"]
        raw = image_bytes(payload["working_png"])
        with Image.open(BytesIO(raw)) as image:
            if (
                list(image.size) != list(meta["preprocessing"]["working_size"])
                or len(meta["regions"]) > 300
            ):
                raise ValueError("Invalid saved image regions or too many characters")
            rows = derive(image, meta, self.gen, edits=payload.get("edits"))
        for row in rows:
            row["page"] = 0
        use = [r for r in rows if r["state"] == "accepted"]
        profile = self.model.train(use, [meta], meta["source"])
        profile["ocr_pages"] = [
            {
                k: meta[k]
                for k in (
                    "raw_text",
                    "text",
                    "orientation",
                    "source",
                    "engine_revision",
                )
            }
        ]
        return {"profile": profile, "rows": rows}

    def render(self, payload, *, motion=()):
        profile = payload.get("profile")
        method = payload.get("method", "geometry")
        if method not in METHODS:
            raise ValueError("Unknown handwriting style method")
        text = unicodedata.normalize("NFC", payload.get("text", ""))
        seed = payload.get("seed", 22426)
        style = factor(payload.get("style", 1.0), 1.7)
        shape = factor(payload.get("shape", 1.0))
        placement = factor(payload.get("placement", 0.65))
        variation = factor(payload.get("variation", 0.25), 3.0)
        neatness = factor(payload.get("neatness", 1.0))
        result = self.studio.generate(
            {
                "text": text,
                "seed": seed,
                "variant": 1 if variation else 0,
                "preset": "natural",
                "controls": {"variation": variation, "neatness": neatness},
            }
        )
        doc = result["document"]
        if style > 0 and profile:
            if (
                profile.get("schema_version") != 1
                or profile.get("kind") != "plotter_image_writer_profile"
                or profile.get("baseline_sha256") != self.gen.model_hash
            ):
                raise ValueError("Profile is incompatible with the classic baseline")
            self._render(
                doc, profile, method, style, shape, placement, neatness, seed, variation
            )
        if motion:
            result["motion"] = self.studio.motion(doc, self.gen, motion)
        return result

    def _render(
        self, doc, profile, method, style, shape, placement, guard, seed, variation
    ):
        scale = style * placement
        known = set(profile["trained_characters"])
        layout = profile["layout"]
        size_profile = layout["script_ink_heights"]
        previous, last_right, last_col = -1, None, None
        width, height = doc["coordinate_system"]["size"]
        mm = np.random.default_rng(seed)
        for glyph in doc["glyphs"]:
            c = glyph["character"]
            origin = np.asarray(glyph["origin"], dtype=float)
            curves = [
                np.asarray(s["curve_parameters"]["segments"]) - origin
                for s in glyph["strokes"]
            ]
            if shape and c not in self.gen.punctuation:
                curves, amount = self.model.transform(
                    profile, c, curves, method, shape * style, guard
                )
            else:
                amount = 0.0
            cov = profile["observed_static_repeats"]["covariance"]
            if cov is not None and variation and c not in self.gen.punctuation:
                movement = (
                    np.clip(mm.multivariate_normal(np.zeros(6), cov), -9, 9)
                    * style
                    * min(1, variation)
                )
                curves = [glyph_transform(v, movement) for v in curves]
            if previous != glyph["line"]:
                previous, last_right, last_col = glyph["line"], None, None
            box = curve_bounds(curves)
            if scale:
                center = box.mean(axis=0)
                ratio = (
                    np.clip(size_profile[family(c)], 0.65, 1.30)
                    if c not in self.gen.punctuation
                    else 1.0
                )
                # Preserve average classic scale and apply a bounded script-size adjustment.
                adjusted = 1 + scale * (ratio - 1)
                curves = [center + (v - center) * adjusted for v in curves]
                box = curve_bounds(curves)
                if last_right is not None and glyph["column"] == last_col + 1:
                    gap = np.clip(layout["ink_gap_over_kanji_height"] * 80, 4, 36)
                    previous_gap = origin[0] + box[0, 0] - last_right
                    origin[0] += scale * (gap - previous_gap)
                if last_right is not None:
                    origin[0] = max(origin[0], last_right + 3 - box[0, 0])
                line_pitch = layout["line_pitch_over_kanji_height"]
                if line_pitch:
                    origin[1] += (
                        glyph["line"]
                        * scale
                        * (np.clip(line_pitch * 80, 102, 168) - 115)
                    )
                origin[1] += (
                    np.clip(layout["ink_baseline_slope"], -0.13, 0.13)
                    * scale
                    * (origin[0] - 30)
                )
            gain = max(0.0, float(-origin[1] - box[0, 1] + 2))
            origin[1] += gain
            for stroke, curve in zip(glyph["strokes"], curves, strict=True):
                positioned = curve + origin
                stroke.update(
                    {
                        "curve_parameters": {"segments": positioned.tolist()},
                        "start": positioned[0, 0].tolist(),
                        "end": positioned[-1, -1].tolist(),
                    }
                )
            glyph.update(
                {
                    "origin": origin.tolist(),
                    "image_style_strength": amount,
                    "training_status": "seen_image" if c in known else "unseen_image",
                }
            )
            last_right, last_col = origin[0] + box[1, 0], glyph["column"]
            width = max(width, last_right + 14)
            height = max(height, origin[1] + box[1, 1] + 14)
        lookup = {
            (g["glyph_index"], s["stroke_id"]): s
            for g in doc["glyphs"]
            for s in g["strokes"]
        }
        for e in doc["pen_events"]:
            if "position" in e:
                s = lookup[e["glyph_index"], e["stroke_id"]]
                e["position"] = s["end"] if e["action"] == "lift" else s["start"]
        doc["coordinate_system"]["size"] = [float(width), float(height)]
        doc["phase24"] = {
            "source": profile["writer"],
            "method": method,
            "style": style,
            "shape": shape,
            "placement": placement,
            "neatness": guard,
            "variation": variation,
            "seed": seed,
        }
