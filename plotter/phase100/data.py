"""Ordered public recordings with explicit observation masks."""

import json
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np

from ..observed_hand.corpus import clean, read_tegaki, resample

POINTS = 24
STROKES = 6
FEATURES = 8
LOD = "https://strokelod.watneru.com/export"
ATTRIBUTION = {
    "Stroke LOD": LOD,
    "Tegaki": "https://github.com/tegaki/tegaki/tree/7a74e442c4130cccc226a7e7c2b683ac94c0cccb/tegaki-lab",
}


def normalized(paths):
    flat = np.concatenate(paths)
    lo, hi = flat.min(0), flat.max(0)
    scale = max(float(np.max(hi - lo)), 1.0)
    return [(p - (lo + hi) / 2) / scale for p in paths]


def example(char, writer, identity, source, paths, session=None):
    xy = np.concatenate(paths)
    return {
        "character": char,
        "writer": writer,
        "id": identity,
        "source": source,
        "session": session,
        "license": "CC BY 4.0" if source == "Stroke LOD" else "GPL-2.0",
        "source_url": ATTRIBUTION[source],
        "context": None,
        "environment": None,
        "points": xy.tolist(),
        "delta_xy": np.diff(xy, axis=0, prepend=xy[:1]).tolist(),
        "stroke_id": np.repeat(np.arange(len(paths)), [len(p) for p in paths]).tolist(),
        "contact": [True] * len(xy),
        "air_observed": False,
        "time_s": [None] * len(xy),
        "pressure": [None] * len(xy),
        "time_mask": [False] * len(xy),
        "pressure_mask": [False] * len(xy),
        "quality": {"points": len(xy), "strokes": len(paths)},
        "paths": [p.tolist() for p in paths],
    }


def read_lod(folder):
    rows = [r for f in sorted(folder.glob("*.json")) for r in json.loads(f.read_text())]
    # Group by the stable contributor ID where available. Do not export names.
    counts = Counter(contributor(r) for r in rows)
    alias = {
        k: f"lod-{i + 1}"
        for i, (k, _) in enumerate(sorted(counts.items(), key=lambda x: (-x[1], x[0])))
        if k
    }
    for r in rows:
        if r["license"] != "https://creativecommons.org/licenses/by/4.0/":
            raise ValueError("Unexpected Stroke LOD license")
        strokes = sorted(r["strokes"], key=lambda s: s["order"])
        if [s["order"] for s in strokes] != list(range(1, len(strokes) + 1)):
            raise ValueError("Invalid pen order")
        paths = []
        for stroke in strokes:
            tokens = stroke["path"].split()
            if (
                not tokens
                or len(tokens) % 3
                or tokens[0] != "M"
                or any(x != "L" for x in tokens[3::3])
            ):
                raise ValueError("Invalid XY path")
            xy = np.asarray(
                list(zip(tokens[1::3], tokens[2::3], strict=True)), dtype=float
            )
            clean(xy)
            paths.append(xy)
        yield example(
            chr(int(r["character"].split("+")[-1], 16)),
            alias.get(contributor(r)),
            r["@id"],
            "Stroke LOD",
            paths,
        )


def contributor(row):
    value = row.get("contributor") or {}
    return (
        str(value.get("@id") or value.get("id") or json.dumps(value, sort_keys=True))
        if value
        else ""
    )


def partition(rows, withheld, calibration):
    seen_ids, seen_shape = set(), set()
    splits = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        key = row["id"]
        shape = sha256(
            json.dumps(row["paths"], separators=(",", ":")).encode()
        ).hexdigest()
        if key in seen_ids or shape in seen_shape:
            continue
        seen_ids.add(key)
        seen_shape.add(shape)
        char, writer = row["character"], row["writer"]
        if len(row["paths"]) > STROKES:
            continue
        if char in withheld:
            fold = "unseen"
        elif writer not in {"lod-1", "lod-2"}:
            fold = "support" if char in calibration else "writer-test"
        else:
            bucket = int(sha256(key.encode()).hexdigest(), 16) % 10
            fold = (
                "within-test"
                if bucket == 0
                else "validation"
                if bucket == 1
                else "train"
            )
        splits[fold].append(row)
    return dict(splits)


def tegaki_rows(path):
    for row in read_tegaki(path):
        yield example(
            row.character,
            row.writer,
            row.sample_id,
            row.source,
            row.paths,
            "/".join(row.sample_id.split("/")[:-1]),
        ) | {"original_fold": row.split}


def array(row):
    paths = normalized([np.asarray(x) for x in row["paths"]])
    values = np.zeros((STROKES, POINTS, 2), dtype=np.float32)
    values[: len(paths)] = [resample(p, POINTS) for p in paths]
    return values, len(paths)


def style_features(rows):
    features = []
    for row in rows:
        p = normalized([np.asarray(x) for x in row["paths"]])
        xy = np.concatenate(p)
        spans = np.ptp(xy, axis=0)
        delta = np.concatenate([np.diff(q, axis=0) for q in p])
        length = np.linalg.norm(delta, axis=1)
        direction = delta / np.maximum(length[:, None], 1e-7)
        inclination = (direction**2).mean(0) if len(delta) else (0.0, 0.0)
        style = [
            *spans,
            *xy.mean(0),
            length.sum() / len(p),
            *inclination,
            len(p) / STROKES,
        ]
        features.append(style)
    return (
        np.mean(features, axis=0, dtype=np.float32)
        if features
        else np.zeros(FEATURES, np.float32)
    )
