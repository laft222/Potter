"""Image preparation, pinned NDLOCR-Lite execution and audited character boxes."""

import math
import os
import subprocess
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label
from skimage.filters import threshold_sauvola

from ..data import read_json

OCR_REVISION = "1f3adc7af311af1ce4cbbd4d9089f30781d01313"
OCR_HOME = Path(f"runs/phase2.4/dependencies/ndlocr-lite-{OCR_REVISION}")


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text) if not c.isspace())


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        previous, row = row, [i]
        for j, right in enumerate(b, 1):
            row.append(
                min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right))
            )
    return row[-1]


def ink(image, *, trace=None):
    im = np.asarray(image.convert("L"), dtype=np.uint8)
    local = threshold_sauvola(im, window_size=29, k=0.13)
    binary = im < np.minimum(local, 219)
    if trace is not None:
        trace["threshold"] = binary
    components, _ = label(binary)
    areas = np.bincount(components.ravel())
    areas[0] = 0
    return areas[components] >= 5


def prepare(path, *, trace=None):
    with Image.open(path) as original:
        if max(original.size) > 16000 or math.prod(original.size) > 30_000_000:
            raise ValueError("Image exceeds 30 megapixels or 16,000 pixels on one side")
        original.load()
        # Preserve file orientation and pixel coordinates. Rotation below is explicitly recorded.
        gray = original.convert("L")
    size = gray.size
    scale = min(1.0, 2700 / max(size))
    gray = gray.resize(tuple(round(s * scale) for s in size), Image.Resampling.LANCZOS)
    if trace is not None:
        trace["resized"] = gray
    raster = np.asarray(gray, dtype=np.float32)
    bg = gaussian_filter(raster, 15)
    corrected = Image.fromarray(
        np.clip(raster * 250 / np.maximum(bg, 15), 0, 255).astype("uint8")
    )
    if trace is not None:
        trace["illumination"] = corrected
    mask = ink(corrected)

    def concentration(count):
        return float(np.sum(count * count) / max(count.sum() ** 2, 1))

    preview = Image.fromarray(mask.astype("uint8") * 255)
    h, w = mask.shape
    axis = 0 if h > 1.45 * w else 1

    def quality(angle):
        rotated = np.asarray(preview.rotate(angle)) > 0
        return concentration(rotated.sum(axis=axis))

    degrees = np.arange(-4, 4.01, 0.5)
    angle = float(max(degrees, key=lambda a: quality(a) - 0.000025 * abs(a)))
    if quality(angle) < 1.035 * quality(0):
        angle = 0.0
    corrected = corrected.rotate(angle, Image.Resampling.BICUBIC, fillcolor=255)
    radians = np.deg2rad(angle)
    rotation = np.array(
        [[np.cos(radians), np.sin(radians)], [-np.sin(radians), np.cos(radians)]]
    )
    center = np.array(corrected.size, dtype=float) / 2
    resized = np.diag(np.array(corrected.size) / size)
    transform = np.eye(3)
    transform[:2, :2] = rotation @ resized
    transform[:2, 2] = center - rotation @ center
    return corrected, {
        "original_size": size,
        "working_size": corrected.size,
        "page_correction_deg": angle,
        "working_from_original": transform.tolist(),
        "method": "grayscale + local background normalization + projection deskew",
    }


def box_original(box, prep):
    x0, y0, x1, y1 = box
    points = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]])
    return (
        (points @ np.linalg.inv(prep["working_from_original"]).T)[:, :2]
        .round(3)
        .tolist()
    )


def run_ocr(image, detector=OCR_HOME):
    script = Path(detector) / "src/ocr.py"
    if not script.is_file():
        raise ValueError(
            "NDLOCR-Lite is unavailable. Set PLOTTER_NDLOCR_HOME or use phase24 fetch-ocr."
        )
    with TemporaryDirectory(prefix="plotter-ocr-") as directory:
        temp = Path(directory)
        file = temp / "page.png"
        image.save(file)
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        command = [
            sys.executable,
            str(script.resolve()),
            "--sourceimg",
            str(file),
            "--output",
            str(temp),
            "--device",
            "cpu",
            "--json-only",
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, env=env, timeout=150
        )
        if result.returncode or not (temp / "page.json").is_file():
            raise ValueError("NDLOCR-Lite failed: " + result.stderr[-1100:])
        result = read_json(temp / "page.json")
        result.get("imginfo", {}).pop("img_path", None)
        return result


def _line_box(row, size):
    area = np.asarray(row.get("boundingBox", ()), dtype=float)
    if area.size == 0:
        return None
    area = area.reshape(-1, 2)
    x0, y0 = np.maximum(0, area.min(axis=0).astype(int))
    x1, y1 = np.minimum(size, np.ceil(area.max(axis=0)).astype(int))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    return [int(x0), int(y0), int(x1), int(y1)]


def lines(raw, size):
    result = []
    for row in raw.get("contents", [[]])[0]:
        text, box = normalize(row.get("text", "")), _line_box(row, size)
        if not text or box is None:
            continue
        x0, y0, x1, y1 = box
        result.append(
            {
                "text": text,
                "box": box,
                "vertical": y1 - y0 > (x1 - x0) * 1.4,
                "detector_confidence": row.get("confidence"),
            }
        )
    vertical = sum(len(r["text"]) for r in result if r["vertical"]) > sum(
        len(r["text"]) for r in result if not r["vertical"]
    )
    result.sort(
        key=lambda r: (
            (-r["box"][0], r["box"][1]) if vertical else (r["box"][1], r["box"][0])
        )
    )
    return vertical, result


def split_transcript(predictions, truth):
    # Align a page-level transcript to an OCR line sequence, keeping its line boxes.
    truth = normalize(truth)
    n, m = len(predictions), len(truth)
    if m < n:
        raise ValueError(
            "Corrected transcript has fewer characters than detected lines"
        )

    @lru_cache(maxsize=None)
    def align(i, start):
        if i == n - 1:
            return distance(predictions[i], truth[start:]), (truth[start:],)
        stop = range(start + 1, m - (n - i - 1) + 1)
        ranked = sorted(stop, key=lambda j: abs(j - start - len(predictions[i])))[:21]
        best = (float("inf"), ())
        for j in ranked:
            head = truth[start:j]
            rest, tail = align(i + 1, j)
            cost = distance(predictions[i], head) + rest
            if cost < best[0]:
                best = cost, (head, *tail)
        return best

    return list(align(0, 0)[1])


def segment(mask, line, text, vertical=False):
    x0, y0, x1, y1 = line
    crop = mask[y0:y1, x0:x1]
    scan = crop.T if vertical else crop
    density = scan.sum(axis=0)
    columns = np.flatnonzero(density)
    if not len(columns) or not text:
        return []
    start, stop = int(columns[0]), int(columns[-1] + 1)
    density = gaussian_filter(density.astype(float), 0.75)
    cumulative = np.r_[0, np.cumsum(scan.sum(axis=0))]
    peak = max(density[start:stop].max(), 1)
    weights = np.array(
        [
            0.43
            if c in "。、「」"
            else 0.60
            if c.isascii()
            else 0.8
            if c in "ゃゅょっァィッャュョ"
            else 1.0
            for c in text
        ]
    )
    typical = (stop - start) / weights.sum()
    positions = {start: (0.0, [])}
    for i, size in enumerate(weights * typical):
        following = {}
        for last, (cost, trail) in positions.items():
            low = max(last + 2, int(last + size * 0.48))
            high = min(stop, int(last + size * 1.62 + 3))
            points = (
                [stop] if i == len(text) - 1 else range(low, min(high, stop - 2) + 1)
            )
            for point in points:
                if point < low or point > high or cumulative[point] == cumulative[last]:
                    continue
                margin = (
                    0.0
                    if point == stop
                    else (density[point - 1] + density[point]) / (2 * peak)
                )
                score = (
                    cost
                    + 1.40 * margin
                    + 0.95 * ((point - last - size) / max(size, 2)) ** 2
                )
                if point not in following or score < following[point][0]:
                    following[point] = score, [*trail, (last, point, margin)]
        positions = dict(sorted(following.items(), key=lambda r: r[1][0])[:75])
        if not positions:
            bounds = np.round(
                start + (stop - start) * np.r_[0, weights.cumsum()] / weights.sum()
            ).astype(int)
            intervals = [
                (start, end, 0.85) for start, end in zip(bounds[:-1], bounds[1:])
            ]
            break
    else:
        intervals = positions[stop][1]
    output = []
    for c, (left, right, margin) in zip(text, intervals, strict=True):
        pts = np.argwhere(scan[:, left:right])
        if len(pts):
            v, u = pts.min(axis=0)
            vv, uu = pts.max(axis=0) + 1
            bounds = (
                [x0 + v, y0 + left + u, x0 + vv, y0 + left + uu]
                if vertical
                else [x0 + left + u, y0 + v, x0 + left + uu, y0 + vv]
            )
        else:
            bounds = (
                [x0, y0 + left, x1, y0 + right]
                if vertical
                else [x0 + left, y0, x0 + right, y1]
            )
        output.append(
            {
                "character": c,
                "box": list(map(int, bounds)),
                "segmentation_confidence": round(
                    float(np.clip(1 - margin, 0.02, 1)), 3
                ),
            }
        )
    return output


def analyze(path, detector=OCR_HOME, *, transcript=None, corrected_path=None):
    corrected, preparation = prepare(path)
    if corrected_path:
        corrected.save(corrected_path)
    raw = run_ocr(corrected, detector)
    vertical, detected = lines(raw, corrected.size)
    if not detected:
        raise ValueError("OCR detected no text lines")
    outputs = [r["text"] for r in detected]
    edited = split_transcript(outputs, transcript) if transcript else outputs
    extraction = []
    mask = ink(corrected)
    for i, (line, text) in enumerate(zip(detected, edited, strict=True)):
        for row in segment(mask, line["box"], text, vertical):
            row["original_polygon"] = box_original(row["box"], preparation)
            row["line"] = i
            extraction.append(row)
    return corrected, {
        "engine": "NDLOCR-Lite 2.0.0",
        "engine_revision": OCR_REVISION,
        "raw_text": "\n".join(outputs),
        "text": "\n".join(edited),
        "labels": "prompt_aligned" if transcript else "ocr",
        "raw_edit_distance_to_prompt": distance("".join(outputs), normalize(transcript))
        if transcript
        else None,
        "orientation": "vertical" if vertical else "horizontal",
        "lines": detected,
        "regions": extraction,
        "preprocessing": preparation,
        "ocr": raw,
    }
