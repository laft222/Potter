"""Fit dimensionless contact profiles from the pinned S-Pen sessions."""

import json
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..phase40.calibration import acquire, observed_stroke
from ..phase40.ink import sample_distance
from ..phase40.source import DATASET, FILES, REVISION, TEST_SESSIONS

GRID = np.linspace(0, 1, 25)


def profiles(points, validated):
    rows = np.array([[row[k] for k in ("x", "y", "t", "p")] for row in points])
    rows = rows[np.r_[True, np.diff(rows[:, 2]) > 0]]
    xy, t, p = rows[:, :2], rows[:, 2] * 0.001, rows[:, 3]
    s = sample_distance(xy)
    q = s / s[-1]
    v = gaussian_filter1d(np.linalg.norm(np.gradient(xy, t, axis=0), axis=1), 1.05)
    r = v / max(float(np.quantile(v, 0.90)), 1e-8)
    keep = np.r_[True, np.diff(q) > 1e-9]
    return (
        np.interp(GRID, q[keep], r[keep]),
        np.interp(GRID, q[keep], p[keep]),
        float(validated[2]),
        float(r[-1]),
    )


def fit(source):
    acquire(source)
    sessions = defaultdict(list)
    duplicates = set()
    for name in FILES:
        with (source / name).open() as file:
            for line in file:
                row = json.loads(line)
                if row["id"] in duplicates:
                    continue
                duplicates.add(row["id"])
                session = row["session_id"]
                for stroke in row["strokes"]:
                    valid = observed_stroke(stroke["points"])
                    if valid is not None:
                        sessions[session].append(profiles(stroke["points"], valid))
    is_held = lambda key: key.split("-")[0] in TEST_SESSIONS
    train = [row for key, rows in sessions.items() if not is_held(key) for row in rows]
    speed = np.median([r[0] for r in train], axis=0)
    load = np.median([r[1] for r in train], axis=0)
    speed_prior = 0.27 + 0.73 * (4 * GRID * (1 - GRID)) ** 0.64
    load_constant = float(np.median(load))
    per_session = []
    for session, rows in sorted(sessions.items()):
        v, p, duration, ending = zip(*rows, strict=True)
        v, p = np.asarray(v), np.asarray(p)
        per_session.append(
            {
                "split": "hold" if is_held(session) else "train",
                "session": session.split("-")[0],
                "strokes": len(rows),
                "duration_median_s": round(float(np.median(duration)), 6),
                "exit_speed_ratio_median": round(float(np.median(ending)), 6),
                "bell_speed_mae": round(float(np.abs(v - speed_prior).mean()), 6),
                "learned_speed_mae": round(float(np.abs(v - speed).mean()), 6),
                "constant_pressure_mae": round(
                    float(np.abs(p - load_constant).mean()), 6
                ),
                "learned_pressure_mae": round(float(np.abs(p - load).mean()), 6),
            }
        )
    model = {
        "schema": "potter-phase80-observed-motion/1",
        "source": f"{DATASET}/tree/{REVISION}",
        "license": "MIT per pinned dataset card",
        "scope": "uncalibrated German S-Pen contact; Japanese transfer experimental",
        "progress": GRID.tolist(),
        "speed": (speed / max(float(np.median(speed)), 0.1)).round(6).tolist(),
        "speed_ratio_to_p90": speed.round(6).tolist(),
        "pressure": load.round(6).tolist(),
        "pressure_delta": (load - np.median(load)).round(6).tolist(),
    }
    return model, per_session
