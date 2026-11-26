"""Fit separate relative-motion and photographed-ink models on real samples."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import (
    binary_dilation,
    convolve,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    label,
)
from skimage.morphology import skeletonize

from ..data import atomic_bytes, digest, download, read_json
from .ink import sample_distance
from .motion import pressure_features
from .source import DATASET, FILES, REVISION, TEST_SESSIONS


def acquire(source):
    for filename, expected in FILES.items():
        path = source / filename
        if not path.is_file():
            atomic_bytes(
                path,
                download(
                    f"{DATASET}/resolve/{REVISION}/data/{filename}", expected, 4_000_000
                ),
            )
        if digest(path) != expected:
            raise ValueError(f"Capture checksum differs for {filename}")


def observed_stroke(points):
    if len(points) < 9:
        return None
    rows = np.asarray(
        [[point.get(k, np.nan) for k in ("x", "y", "t", "p")] for point in points],
        dtype=float,
    )
    if not np.isfinite(rows).all() or np.any((rows[:, 3] < 0) | (rows[:, 3] > 1)):
        return None
    xy, ms, pressure = rows[:, :2], rows[:, 2], rows[:, 3]
    if np.any(np.diff(ms) < 0):
        return None
    keep = np.r_[True, np.diff(ms) > 0]
    xy, t, pressure = xy[keep], ms[keep] * 0.001, pressure[keep]
    if len(t) < 9 or t[-1] - t[0] < 0.050 or np.ptp(pressure) < 0.065:
        return None
    distance = sample_distance(xy)
    if distance[-1] < 8 or np.max(np.diff(t)) > 0.075:
        return None
    q = distance / distance[-1]
    velocity = gaussian_filter1d(
        np.linalg.norm(np.gradient(xy, t, axis=0), axis=1), 1.05
    )
    direction = np.gradient(gaussian_filter1d(xy, 0.70, axis=0), axis=0)
    angle = np.unwrap(np.arctan2(direction[:, 1], direction[:, 0]))
    # Use relative radial change. The device coordinates carry no mm calibration.
    turning = np.abs(gaussian_filter1d(np.gradient(angle), 1)) / np.maximum(
        np.gradient(q) * 7, 0.009
    )
    x = pressure_features(q, turning, velocity / max(np.median(velocity), 1.0e-6))
    return x, pressure, t[-1] - t[0], float(velocity.max())


def fit_pressure(source):
    records = defaultdict(list)
    ids = defaultdict(set)
    seen = set()
    for name in FILES:
        with (source / name).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                session = row["session_id"]
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                split = "hold" if session.split("-")[0] in TEST_SESSIONS else "train"
                ids[split].add(session)
                for st in row["strokes"]:
                    one = observed_stroke(st["points"])
                    if one is not None:
                        records[(split, session)].append(one)
    if ids["train"] & ids["hold"]:
        raise ValueError("S-Pen session appears on both sides of the split")
    # Every captured stroke contributes the same total weight regardless of duration.
    train = [
        item
        for (split, _), strokes in records.items()
        if split == "train"
        for item in strokes
    ]
    x, y = (
        np.concatenate([a / np.sqrt(len(b)) for a, b, _, _ in train]),
        np.concatenate([b / np.sqrt(len(b)) for _, b, _, _ in train]),
    )
    coef = np.linalg.solve(x.T @ x + np.diag([0.05] + [3.1] * 6), x.T @ y)
    median = float(np.mean([np.median(b) for _, b, _, _ in train]))
    rows = []
    for (split, session), strokes in sorted(records.items()):
        rows.append(
            {
                "split": split,
                "session": session.split("-")[0],
                "strokes": len(strokes),
                "contact_duration_median_s": float(
                    np.median([c for _, _, c, _ in strokes])
                ),
                "constant_pressure_mae": float(
                    np.mean([np.abs(b - median).mean() for _, b, _, _ in strokes])
                ),
                "fit_pressure_mae": float(
                    np.mean(
                        [
                            np.abs(b - np.clip(a @ coef, 0, 1)).mean()
                            for a, b, _, _ in strokes
                        ]
                    )
                ),
            }
        )
    return coef, rows


def photo_crop(path, polygon):
    xy = np.asarray(polygon, dtype=float)
    lo, hi = np.floor(xy.min(0) - 5).astype(int), np.ceil(xy.max(0) + 5).astype(int)
    with Image.open(path) as photo:
        faded = ImageOps.exif_transpose(photo).convert("RGB").crop((*lo, *hi))
    region = Image.new("1", faded.size)
    ImageDraw.Draw(region).polygon([tuple(p - lo) for p in xy], fill=1)
    return faded, np.asarray(region, dtype=bool)


def ridge_samples(image, domain):
    gray = np.asarray(ImageOps.grayscale(image), dtype=float) + 2
    ambient = gaussian_filter(gray, 8)
    contrast = np.clip(-np.log(gray / np.maximum(ambient, 1e-8)), 0, 3.5)
    ids, _ = label((contrast > 0.235) & domain)
    mask = (ids > 0) & (np.bincount(ids.ravel())[ids] >= 10)
    ridge = skeletonize(mask)
    degree = convolve(ridge.astype("uint8"), np.ones((3, 3), dtype="uint8"))
    junction = binary_dilation(ridge & (degree > 3), iterations=3)
    dist = distance_transform_edt(mask)
    valid = ridge & ~junction & (degree == 3) & (dist >= 1.20)
    widths = 2 * dist[valid] - 0.65
    density = contrast[valid]
    if len(widths) < 90 or np.median(density) < 0.22:
        return None
    return widths, density


def fit_ink(source):
    if not (source / "manifest.json").is_file():
        raise ValueError(
            "Prepare Phase 3.0 JaWildText sources before photo calibration"
        )
    manifest = read_json(source / "manifest.json")
    sections = []
    for page, row in manifest["pages"].items():
        # Hold out every page of the two writers with source ids 3 and 19.
        split = "hold" if row["writer"] in {"jawild_3", "jawild_19"} else "train"
        for index, line in enumerate(row["polygons"], 1):
            result = ridge_samples(*photo_crop(source / f"{page}.jpg", line["polygon"]))
            if result is None:
                continue
            width, density = result
            u = np.clip(width / np.median(width) - 1, -0.75, 1.30)
            v = np.clip(density / np.median(density) - 1, -0.75, 1.3)
            sections.append((page, index, row["writer"], split, width, density, u, v))
    train = [r for r in sections if r[3] == "train"]
    # Equal weights for lines with different resolutions and numbers of ink pixels.
    slope = float(
        np.clip(
            np.mean([np.mean(u * v) for *_, u, v in train])
            / (0.012 + np.mean([np.mean(u * u) for *_, u, v in train])),
            0,
            1.1,
        )
    )
    rows = []
    for page, index, writer, split, width, density, u, v in sections:
        rows.append(
            {
                "page": page,
                "line": index,
                "writer": writer,
                "split": split,
                "ridge_points": len(u),
                "width_p10_px": float(np.quantile(width, 0.1)),
                "width_p50_px": float(np.quantile(width, 0.5)),
                "width_p90_px": float(np.quantile(width, 0.9)),
                "relative_density_p10": float(np.quantile(density, 0.1)),
                "relative_density_p50": float(np.quantile(density, 0.5)),
                "relative_density_p90": float(np.quantile(density, 0.9)),
                "flat_mae": float(np.mean(np.abs(v))),
                "fit_mae": float(np.mean(np.abs(v - slope * u))),
            }
        )
    return slope, rows


def calibration(
    spen=Path("runs/phase4.0/sources"), scans=Path("runs/phase3.0/sources")
):
    acquire(spen)
    coef, online = fit_pressure(spen)
    slope, photo = fit_ink(scans)
    result = {
        "schema": "potter-ink-calibration/1",
        "pressure_coefficients": coef.round(9).tolist(),
        "ink_relative_slope": round(slope, 8),
        "source_pressure": f"{DATASET}/tree/{REVISION}",
        "source_pressure_license": "MIT (dataset card)",
        "source_scans": "JaWildText, Apache-2.0; page IDs with writer-disjoint holdout",
        "limits": "S-Pen pressure is relative; photographed ink has no matched force or timing",
    }
    return result, online, photo
