"""Register ordered KanjiVG curves to observed ink, preserving the original boxes."""

import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

from ..geometry import CELL, arc_samples
from ..phase2.data import estimate
from ..phase12.curves import warp_glyph
from ..phase13.letter import curve_bounds
from ..raster import image_points
from .ocr import box_original, ink

RESOLUTION = 144


def normalization(box, reference):
    """Resize and paste parameters used by normalizing a thresholded crop."""
    extent = np.asarray(box[2:]) - box[:2]
    rect = curve_bounds(reference)
    scale = min(88.0, np.ptp(rect, axis=0).max()) / max(extent)
    size = np.maximum(1, np.round(extent * scale / CELL * RESOLUTION).astype(int))
    center = np.clip(rect.mean(axis=0), 17, 92) / CELL * RESOLUTION
    left = np.clip(np.round(center - size / 2).astype(int), 1, RESOLUTION - size - 1)
    return size, left


def normalized_ink(mask, box, reference):
    x0, y0, x1, y1 = box
    crop = mask[y0:y1, x0:x1]
    if min(crop.shape) < 2 or not crop.any():
        raise ValueError("Character box has insufficient visible ink")
    size, left = normalization(box, reference)
    dest = Image.new("L", (RESOLUTION, RESOLUTION))
    patch = Image.fromarray(crop.astype("uint8") * 255).resize(
        tuple(size), Image.Resampling.NEAREST
    )
    dest.paste(patch, tuple(left))
    return np.asarray(dest) > 0


def derive(image, analysis, gen, *, edits=None):
    mask = ink(image)
    out = []
    edits = edits or {}
    allowed = gen.glyphs
    width, height = image.size
    for i, source in enumerate(analysis["regions"]):
        edit = edits.get(str(i), {})
        c = edit.get("character", source["character"])
        if not isinstance(c, str) or len(c) != 1:
            raise ValueError("Each region must represent one Unicode character")
        box = edit.get("box", source["box"])
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(type(x) is not int for x in box)
            or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)
        ):
            raise ValueError(f"Invalid region coordinates for {i}")
        row = {
            **source,
            "character": c,
            "box": box,
            "index": i,
            "original_polygon": box_original(box, analysis["preprocessing"]),
            "approved": bool(edit.get("approved", False)),
            "state": "queued",
            "kind": "estimated_from_static_image",
        }
        out.append(row)
        if edit.get("excluded"):
            row["state"] = "excluded"
        elif c not in allowed or c in gen.punctuation:
            row["state"] = "unsupported"
        else:
            glyph = allowed[c]
            ref = [p.cubics for p in glyph.strokes]
            try:
                raster = normalized_ink(mask, box, ref)
                record = estimate(glyph, raster)
            except ValueError:
                row["state"] = "insufficient_ink"
                continue
            result = warp_glyph(glyph, record["global"], record["local"])
            confidence = record["confidence"] * (
                0.48 + 0.52 * source["segmentation_confidence"]
            )
            if not edit.get("approved"):
                line = analysis["lines"][source["line"]]
                if (
                    analysis["labels"] == "ocr"
                    and line["detector_confidence"] is not None
                ):
                    confidence *= min(1.0, float(line["detector_confidence"]) + 0.18)
            row.update(record)
            box_span = np.ptp(np.array(box).reshape(2, 2), axis=0)
            row.update(
                {
                    "confidence": confidence,
                    "curves": [p.tolist() for p in result],
                    "reference": [p.tolist() for p in ref],
                    "ink_skeleton": image_points(skeletonize(raster)).round(4).tolist(),
                    "features": {
                        "observed_ink_aspect": float(box_span[0] / max(box_span[1], 1)),
                        "observed_ink_density": float(
                            mask[box[1] : box[3], box[0] : box[2]].mean()
                        ),
                        "estimated_stroke_count": len(result),
                        "estimated_stroke_lengths": [
                            float(
                                np.linalg.norm(
                                    np.diff(arc_samples(p, 31), axis=0), axis=1
                                ).sum()
                            )
                            for p in result
                        ],
                    },
                    "state": "accepted" if confidence >= 0.27 else "low_confidence",
                }
            )
    return out
