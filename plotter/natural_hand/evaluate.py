"""Recognition is offline evaluation only. Style and structure are separate proxies."""

import subprocess
import unicodedata
from collections import defaultdict
from itertools import combinations, pairwise

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

from ..geometry import arc_samples
from ..phase24.ocr import distance, lines, run_ocr
from ..phase31.metrics import sample


def normalize(text, *, punctuation=True):
    return "".join(
        c
        for c in unicodedata.normalize("NFKC", text)
        if not c.isspace()
        and (punctuation or not unicodedata.category(c).startswith("P"))
    )


def cer(expected, actual, *, punctuation=True):
    a, b = (normalize(s, punctuation=punctuation) for s in (expected, actual))
    return distance(a, b) / max(len(a), 1)


def recognize_tesseract(image, assets, vertical):
    lang, psm = ("jpn_vert", "5") if vertical else ("jpn", "6")
    cmd = [
        "tesseract",
        str(image),
        "stdout",
        "--tessdata-dir",
        str(assets),
        "-l",
        lang,
        "--psm",
        psm,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=90)
    return result.stdout


def recognize_ndl(image):
    _, rows = lines(run_ocr(image), image.size)
    return "".join(r["text"] for r in rows)


def geometry(points):
    span = np.maximum(np.ptp(points, axis=0), 0.1)
    center = points.mean(0)
    xy = (points - center) / max(span)
    covariance = xy.T @ xy / max(len(xy), 1)
    separation = np.sqrt(
        (covariance[0, 0] - covariance[1, 1]) ** 2 + 4 * covariance[0, 1] ** 2
    )
    return {
        "log_aspect": float(np.log(span[0] / span[1])),
        "diagonal_moment": float(covariance[0, 1]),
        "anisotropy": float(separation),
        "scatter": float(np.trace(covariance)),
        "centroid_ratio": float(((center - points.min(0)) / span)[0]),
    }


def distributions(writer, records, methods):
    hist = defaultdict(lambda: defaultdict(list))
    for row in records:
        for k, v in geometry(np.asarray(row["page_ink_skeleton"])).items():
            hist["raw"][k].append(v)
    chars = "".join(row["character"] for row in records)
    for method in methods:
        for i in range(0, len(chars), 48):
            doc = writer.make(chars[i : i + 48], method=method, seed=3607 + i)
            for g in doc["glyphs"]:
                p = np.concatenate(
                    sample([np.asarray(s["cubics"]) for s in g["strokes"]])
                )
                for k, v in geometry(p).items():
                    hist[method][k].append(v)
    return [
        {
            "method": m,
            "feature": k,
            "n": len(v),
            "mean": float(np.mean(v)),
            "sd": float(np.std(v)),
            "wasserstein_to_raw": float(wasserstein_distance(hist["raw"][k], v)),
        }
        for m, features in hist.items()
        for k, v in features.items()
    ]


def structure(document):
    strokes = [
        np.asarray(s["cubics"]) for g in document["glyphs"] for s in g["strokes"]
    ]
    gap = [
        float(np.linalg.norm(p[:-1, -1] - p[1:, 0], axis=-1).max())
        for p in strokes
        if len(p) > 1
    ]
    nearest = defaultdict(list)
    mark_gaps = []
    for g in document["glyphs"]:
        xy = [arc_samples(np.asarray(s["cubics"]), 25) for s in g["strokes"]]
        nearest[g["line"]].append(np.concatenate(xy))
        letter = unicodedata.normalize("NFD", g["character"])
        n = 2 if letter.endswith("\u3099") else 1 if letter.endswith("\u309a") else 0
        if n and len(xy) > n:
            body = cKDTree(np.concatenate(xy[:-n]))
            smallest = float(body.query(np.concatenate(xy[-n:]))[0].min())
            if n == 2:
                smallest = min(smallest, float(cKDTree(xy[-1]).query(xy[-2])[0].min()))
            mark_gaps.append(smallest)
    adjacent = [
        float(cKDTree(a).query(b)[0].min())
        for glyphs in nearest.values()
        for a, b in pairwise(glyphs)
    ]
    return {
        "glyphs": len(document["glyphs"]),
        "strokes": len(strokes),
        "max_cubic_seam": max(gap, default=0.0),
        "minimum_adjacent_centerline_distance": min(adjacent, default=None),
        "minimum_kana_mark_clearance": min(mark_gaps, default=None),
        "visible_stroke_count": sum(
            np.ptp(p.reshape(-1, 2), axis=0).max() > 0.03 for p in strokes
        ),
        "fallback": sum(g["source"].startswith("fallback") for g in document["glyphs"]),
    }


def repeat_variation(document):
    groups = defaultdict(list)
    for glyph in document["glyphs"]:
        strokes = [np.asarray(s["cubics"]) for s in glyph["strokes"]]
        points = np.concatenate([arc_samples(p, 20) for p in strokes])
        groups[glyph["character"]].append(points - points.mean(0))
    rows = []
    for c, points in groups.items():
        if len(points) < 2:
            continue
        differences = [
            np.linalg.norm(a - b, axis=-1) for a, b in combinations(points, 2)
        ]
        rows.append(
            {
                "character": c,
                "repeats": len(points),
                "style": document["style"],
                "method": document["method"],
                "average_point_variation": float(np.mean(differences)),
            }
        )
    return rows
