"""Generate diagnostic artwork and simulated speed/pressure steps for calibration."""

import copy
import hashlib
import json

import numpy as np

from .compiler import track_for

PATTERNS = {
    "line": "直線",
    "circle": "円",
    "grid": "格子",
    "curve": "曲線",
    "speed": "速度比較",
    "pressure": "相対筆圧比較",
}


def straight(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.linspace(a, b, 4).tolist()


def strokes(kind):
    if kind == "line":
        return [
            [straight((10, 12), (78, 12))],
            [straight((10, 18), (10, 57))],
            [straight((20, 20), (78, 57))],
        ]
    if kind == "circle":
        x, y, r, k = 44, 36, 22, 22 * 0.5522847498
        return [
            [
                [[x + r, y], [x + r, y + k], [x + k, y + r], [x, y + r]],
                [[x, y + r], [x - k, y + r], [x - r, y + k], [x - r, y]],
                [[x - r, y], [x - r, y - k], [x - k, y - r], [x, y - r]],
                [[x, y - r], [x + k, y - r], [x + r, y - k], [x + r, y]],
            ]
        ]
    if kind == "grid":
        return [[straight((x, 10), (x, 62))] for x in range(10, 81, 10)] + [
            [straight((10, y), (80, y))] for y in range(12, 63, 10)
        ]
    if kind == "curve":
        return [
            [
                [[10, 34], [25, 6], [38, 62], [53, 34]],
                [[53, 34], [65, 7], [68, 57], [80, 34]],
            ]
        ]
    if kind in ("speed", "pressure"):
        return [[straight((10, y), (80, y))] for y in (12, 22, 32, 42, 52)]
    raise ValueError("校正パターンが不明です。")


def pattern(kind):
    curves = strokes(kind)
    doc = {
        "text": PATTERNS[kind],
        "style": "calibration",
        "direction": "horizontal",
        "frame_units": [[0, 0], [920, 720]],
        "glyphs": [
            {
                "character": "－",
                "strokes": [{"cubics": (np.asarray(c) * 10).tolist()} for c in curves],
            }
        ],
    }
    track = copy.deepcopy(track_for(doc))
    clock, stroke_index = 0.0, 0
    for row in track["events"]:
        s = row["samples"]
        t = np.asarray(s["t_s"])
        u = (t - t[0]) / (t[-1] - t[0])
        duration = t[-1] - t[0]
        factor = 1.0
        if row["state"] == "contact":
            if kind == "speed":
                length = float(
                    np.linalg.norm(np.diff(s["xy_mm"], axis=0), axis=1).sum()
                )
                factor = length / (8 + stroke_index * 4) / duration
            if kind == "pressure":
                envelope = np.minimum(1, np.minimum(u * 12, (1 - u) * 12))
                s["pressure_rel"] = (envelope * (0.14 + stroke_index * 0.18)).tolist()
            stroke_index += 1
        s["t_s"] = (clock + (t - t[0]) * factor).round(7).tolist()
        for key, divisor in (
            ("speed_mm_s", factor),
            ("velocity_mm_s", factor),
            ("accel_mm_s2", factor**2),
        ):
            s[key] = (np.asarray(s[key]) / divisor).round(7).tolist()
        clock = s["t_s"][-1]
    # The generated timing or pressure differs from the Phase 4.0 template.
    track.pop("motion_sha256", None)
    track["motion_sha256"] = hashlib.sha256(
        json.dumps(track, sort_keys=True).encode()
    ).hexdigest()
    return track
