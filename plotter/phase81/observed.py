"""Fit a conditional speed and pressure prior on disjoint captured sessions."""

import json
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..geometry import arc_samples
from ..phase40.calibration import acquire, observed_stroke
from ..phase40.source import DATASET, FILES, REVISION, TEST_SESSIONS
from ..phase80.observed import GRID, profiles


def geometry_features(xy, length_ratio):
    chord = xy[-1] - xy[0]
    tangent = np.diff(gaussian_filter1d(xy, 0.75, axis=0), axis=0)
    angles = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    distance = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    orientation = chord / max(np.linalg.norm(chord), 1e-8)
    return np.array(
        [
            np.clip(np.log(max(length_ratio, 0.025)), -2.8, 2.8),
            np.clip(np.abs(np.diff(angles)).sum(), 0, 5),
            np.linalg.norm(chord) / max(distance, 1e-8),
            *orientation,
        ]
    )


def fit(source):
    acquire(source)
    sessions = defaultdict(list)
    seen = set()
    for filename in FILES:
        with (source / filename).open() as file:
            for line in file:
                row = json.loads(line)
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                for stroke in row["strokes"]:
                    points = stroke["points"]
                    valid = observed_stroke(points)
                    if valid is None:
                        continue
                    xy = np.array([[p["x"], p["y"]] for p in points])
                    speed, pressure, _, _ = profiles(points, valid)
                    size = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
                    sessions[row["session_id"].split("-")[0]].append(
                        (xy, size, speed, pressure)
                    )
    median = float(
        np.median(
            [
                item[1]
                for key, rows in sessions.items()
                if key not in TEST_SESSIONS
                for item in rows
            ]
        )
    )
    shaped = {
        key: [
            (geometry_features(xy, size / median), np.r_[v, p])
            for xy, size, v, p in rows
        ]
        for key, rows in sessions.items()
    }
    train = [
        r for key, rows in shaped.items() if key not in TEST_SESSIONS for r in rows
    ]
    x, y = map(np.asarray, zip(*train, strict=True))
    avg, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 0.01)
    normalized = (x - avg) / scale
    center = np.median(y, axis=0)
    coefs = np.linalg.solve(
        normalized.T @ normalized + np.eye(x.shape[1]) * 78, normalized.T @ (y - center)
    )
    scores = []
    for key, rows in sorted(shaped.items()):
        sample, target = map(np.asarray, zip(*rows, strict=True))
        fitted = np.clip(center + ((sample - avg) / scale) @ coefs, 0, 1.65)
        count = len(GRID)
        scores.append(
            {
                "session": key,
                "split": "test" if key in TEST_SESSIONS else "train",
                "count": len(rows),
                "global_speed_mae": float(
                    np.abs(target[:, :count] - center[:count]).mean()
                ),
                "conditional_speed_mae": float(
                    np.abs(target[:, :count] - fitted[:, :count]).mean()
                ),
                "global_pressure_mae": float(
                    np.abs(target[:, count:] - center[count:]).mean()
                ),
                "conditional_pressure_mae": float(
                    np.abs(target[:, count:] - fitted[:, count:]).mean()
                ),
            }
        )
    model = {
        "source": f"{DATASET}/tree/{REVISION}",
        "license": "MIT (dataset card)",
        "training_median_length_source_units": median,
        "feature_order": [
            "relative length",
            "turn variation",
            "chord ratio",
            "direction x",
            "direction y",
        ],
        "grid": GRID.tolist(),
        "average": avg.tolist(),
        "scale": scale.tolist(),
        "center": center.tolist(),
        "coefficients": coefs.tolist(),
    }
    return model, scores


def predictor(model):
    avg, scale, center, coefs = map(
        np.asarray, [model[k] for k in ("average", "scale", "center", "coefficients")]
    )

    def prediction(curves, median):
        xy = arc_samples(curves, 33)
        size = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        values = center + ((geometry_features(xy, size / median) - avg) / scale) @ coefs
        v, p = np.split(values, 2)
        return {
            "progress": model["grid"],
            "speed": v / max(float(np.median(v)), 0.1),
            "pressure_delta": p - np.median(p),
        }

    return prediction
