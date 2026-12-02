"""Measure ordered line observations using the existing manuscript segmentation."""

import json
import unicodedata
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from time import time_ns
from urllib.request import urlopen

import numpy as np

from ..data import atomic_bytes, digest, read_json, write_json
from ..phase2.data import read_pack
from ..phase24.ocr import ink, normalize, prepare, segment
from ..phase25.common import category
from ..phase25.layout import optical_distance
from ..phase26.external import ENDPOINT, REVISION
from ..phase31.metrics import apply
from ..phase34.source import fetch_support

TRAIN = ("28", "38", "42", "49", "68", "93", "4", "56", "62", "65", "100", "117", "126")
VALID = ("45", "60", "69", "85")


def signals(clouds, axis, em):
    """Measure observed geometry on the paper grid, in units of the page em."""
    cross = 1 - axis
    centers = np.array([p.mean(0) for p in clouds])
    spans = [np.maximum(np.ptp(p, axis=0), 1.0) for p in clouds]
    x = (centers[:, axis] - centers[0, axis]) / em
    y = centers[:, cross] / em
    slope, intercept = (
        np.polyfit(x, y, 1)
        if len(x) > 1 and np.ptp(x) > 0.02
        else (0.0, float(y.mean()))
    )
    tilt = []
    for p in clouds:
        c = p - p.mean(0)
        cov = c.T @ c
        tilt.append(float(cov[0, 1] / max(1e-9, np.trace(cov))))
    gaps = [
        optical_distance(a, b, axis, strip=0.045 * em)[0] / em
        for a, b in pairwise(clouds)
    ]
    initial = float(np.median(gaps)) if gaps else 0.1
    data = np.column_stack(
        (
            np.log(np.asarray(spans)[:, cross] / em),
            tilt,
            y - slope * x - intercept,
            [initial, *gaps],
        )
    )
    return data, float(slope), float(intercept)


def observe(job):
    raw, metadata, name, split = job
    if digest(raw) != metadata["sha256"]:
        raise ValueError(f"Original image mismatch for {name}")
    page, prep = prepare(raw)
    mask = ink(page)
    matrix = np.asarray(prep["working_from_original"])
    lines = []
    for polygon in metadata["polygons"]:
        direction = polygon["direction"]
        axis = int(direction == "vertical")
        px = apply(np.asarray(polygon["polygon"]), matrix)
        low = np.maximum(np.floor(px.min(0)).astype(int), 0)
        high = np.minimum(np.ceil(px.max(0)).astype(int), page.size)
        text = normalize(polygon["text"])
        if len(text) < 5 or np.any(low >= high):
            continue
        cut = segment(mask, [*low, *high], text, bool(axis))
        chars, clouds = [], []
        for r in cut:
            left, top, right, bottom = r["box"]
            y, x = np.nonzero(mask[top:bottom, left:right])
            if len(x) < 7:
                break
            xy = np.column_stack((x + left, y + top)).astype(float)
            clouds.append(xy[:: max(1, len(x) // 1400)])
            chars.append(unicodedata.normalize("NFKC", r["character"]))
        # Keep whole lines, so missing glyphs do not create false adjacency.
        if len(clouds) == len(text):
            lines.append((axis, chars, clouds))
    pixel_sizes = defaultdict(list)
    for axis, chars, clouds in lines:
        for ch, p in zip(chars, clouds, strict=True):
            if category(ch) == "kanji":
                pixel_sizes[axis].append(np.ptp(p, axis=0)[1 - axis])
    result = []
    for axis, chars, clouds in lines:
        em = max(
            10.0,
            float(
                np.median(
                    pixel_sizes[axis] or [np.ptp(p, axis=0)[1 - axis] for p in clouds]
                )
            ),
        )
        values, slope, baseline = signals(clouds, axis, em)
        start = float(clouds[0][:, axis].min() / em)
        result.append(
            {
                "page": name,
                "writer": metadata["writer"],
                "split": split,
                "direction": "vertical" if axis else "horizontal",
                "text": "".join(chars),
                "values": values.tolist(),
                "slope": slope,
                "baseline": baseline,
                "start": start,
                "center_steps": (np.diff([p.mean(0)[axis] for p in clouds]) / em).tolist(),
                "ink_span": (np.asarray([np.ptp(p, axis=0) for p in clouds]) / em).tolist(),
            }
        )
    for direction in ("horizontal", "vertical"):
        group = [r for r in result if r["direction"] == direction]
        if not group:
            continue
        starts = [r["start"] for r in group]
        ordered = sorted(
            group, key=lambda r: r["baseline"], reverse=direction == "vertical"
        )
        for i, r in enumerate(ordered):
            r["indent"] = r["start"] - float(np.median(starts))
            r["pitch"] = abs(r["baseline"] - ordered[i - 1]["baseline"]) if i else None
    print(name, split, len(result), flush=True)
    return result


def acquire_vertical(root, output):
    local = output / "vertical-manifest.json"
    published = root / "docs/paragraph-rhythm-results/vertical-manifest.json"
    manifest = local if local.is_file() else published
    if not manifest.is_file():
        raise ValueError("The fixed JaWildText vertical-page manifest is missing")
    pages = read_json(manifest)
    missing = [p for p in pages if not (output / f"{p}.jpg").is_file()]
    if not missing:
        return pages
    with urlopen(f"{ENDPOINT}&rhythm={time_ns()}", timeout=45) as f:
        urls = {
            x["row"]["image_id"]: x["row"]["image"]["src"] for x in json.load(f)["rows"]
        }
    for p in missing:
        url = urls[p]
        if REVISION not in url.split("?")[0]:
            raise ValueError("Unexpected JaWildText revision")
        with urlopen(url, timeout=60) as f:
            raw = f.read(18 * 1024**2 + 1)
        if len(raw) > 18 * 1024**2:
            raise ValueError("JaWildText source image exceeds its byte limit")
        from hashlib import sha256

        if sha256(raw).hexdigest() != pages[p]["sha256"]:
            raise ValueError(f"Source image hash changed for {p}")
        atomic_bytes(output / f"{p}.jpg", raw)
    return pages


def observations(root, out, workers):
    cached = out / "observations.json"
    if cached.is_file():
        return read_json(cached)
    previous = root / "runs/phase2.9"
    support = root / "runs/teacher-retraining"
    meta = read_json(previous / "extra/sources/manifest.json")["pages"]
    held = root / "runs/phase3.0/sources"
    test = read_json(held / "manifest.json")["pages"]
    extra = out / "sources"
    vertical = acquire_vertical(root, extra)
    support_rows = read_pack(previous / "support.json.gz")
    if any(
        not (support / "sources" / f"{r['source_page']}.jpg").is_file()
        for r in support_rows
    ):
        fetch_support(support_rows, previous / "extra/sources/manifest.json", support)
    jobs = []
    assert not set(test) & set(TRAIN + VALID)
    for p in TRAIN + VALID:
        if p in vertical:
            raw, record = extra / f"{p}.jpg", vertical[p]
        elif (support / "sources" / f"{p}.jpg").is_file():
            raw, record = support / "sources" / f"{p}.jpg", meta[p]
        else:
            continue
        jobs.append((raw, record, p, "train" if p in TRAIN else "validation"))
    jobs.extend((held / f"{p}.jpg", r, p, "test") for p, r in test.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [line for page in pool.map(observe, jobs) for line in page]
    write_json(cached, rows)
    return rows
