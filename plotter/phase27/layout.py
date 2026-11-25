"""Learn glyph extents, sequence gaps and line rhythm in native scan coordinates."""

from collections import defaultdict
from itertools import pairwise

import numpy as np

from ..geometry import arc_samples
from ..phase25.common import bounds, category, cloud
from ..phase25.layout import optical_distance

CATEGORIES = ("kanji", "hiragana", "katakana", "small", "latin", "digit", "punct")


def categories(c):
    k = category(c) if c else None
    return [float(k == v) for v in CATEGORIES]


def metrics(paths):
    pts = cloud(paths, 20)
    extent = np.maximum(np.ptp(pts, axis=0), 0.5)
    length = sum(
        np.linalg.norm(np.diff(arc_samples(p, 20), axis=0), axis=1).sum() for p in paths
    )
    return [
        *np.log(extent / 80.0),
        len(paths) / 12.0,
        length / max(1, np.prod(extent)) * 12.0,
    ]


def features(c, prev, nxt, chars):
    s = chars[c]
    return np.r_[
        1.0,
        s,
        categories(c),
        categories(prev),
        categories(nxt),
        float(prev == ""),
        float(nxt == ""),
        float(category(c) == category(prev) if prev else False),
    ]


def pair_features(a, b, chars):
    return np.r_[
        1.0,
        chars[a],
        chars[b],
        categories(a),
        categories(b),
        float(category(a) == category(b)),
        float(b in "、。！？!?・"),
    ]


def observations(rows, gen, direction="horizontal"):
    if len(rows) < 4:
        return None
    axis = int(direction == "vertical")
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["line"]].append(r)
    em = np.median(
        [
            np.ptp(r["ink_box"], axis=0)[1]
            for r in rows
            if category(r["character"]) == "kanji"
        ]
        or [np.ptp(r["ink_box"], axis=0)[1] for r in rows]
    )
    if em < 4.0:
        return None
    glyphs, gaps, lines = [], [], []
    chars = {
        r["character"]: metrics([p.cubics for p in gen.glyphs[r["character"]].strokes])
        for r in rows
    }
    for line, part in grouped.items():
        entries = sorted(part, key=lambda r: r["index"])
        centers = (
            np.array([np.asarray(r["ink_box"]).mean(0) for r in entries]) / em * 80.0
        )
        base = np.median(
            [
                p[1 - axis]
                for r, p in zip(entries, centers, strict=True)
                if category(r["character"]) == "kanji"
            ]
            or centers[:, 1 - axis].tolist()
        )
        if len(entries) >= 3 and np.ptp(centers[:, axis]) > 5:
            slope = float(np.polyfit(centers[:, axis], centers[:, 1 - axis], 1)[0])
            lines.append((line, float(base), slope))
        for i, (entry, center) in enumerate(zip(entries, centers, strict=True)):
            c = entry["character"]
            p = (
                entries[i - 1]["character"]
                if i and entries[i - 1]["index"] == entry["index"] - 1
                else ""
            )
            n = (
                entries[i + 1]["character"]
                if i < len(entries) - 1
                and entries[i + 1]["index"] == entry["index"] + 1
                else ""
            )
            extent = np.maximum(np.ptp(entry["ink_box"], axis=0), 0.5) / em
            vec = features(c, p, n, chars)
            glyphs.append(
                {
                    "character": c,
                    "index": entry["index"],
                    "line": line,
                    "features": vec.tolist(),
                    "target": [*np.log(extent), (center[1 - axis] - base) / 80.0],
                    "density": entry["density"],
                    "ink_area": entry["ink_amount"] / em**2,
                }
            )
        for a, b in pairwise(entries):
            if b["index"] - a["index"] != 1:
                continue
            left = np.asarray(a["page_ink_skeleton"]) * 80.0 / em
            right = np.asarray(b["page_ink_skeleton"]) * 80.0 / em
            if min(len(left), len(right)) < 3:
                continue
            d, low, sections = optical_distance(left, right, axis)
            if sections < 3 or not -9.0 < d < 100.0:
                continue
            gaps.append(
                {
                    "left": a["character"],
                    "right": b["character"],
                    "left_index": a["index"],
                    "right_index": b["index"],
                    "features": pair_features(
                        a["character"], b["character"], chars
                    ).tolist(),
                    "optical_gap": float(d),
                    "minimum": float(low),
                }
            )
    return {
        "glyphs": glyphs,
        "gaps": gaps,
        "lines": lines,
        "em_pixels": float(em),
        "direction": direction,
    }


def ridge(x, y, strength):
    penalty = np.eye(x.shape[1]) * strength
    penalty[0, 0] = 0.002
    # Downweight gross mislabeled crop measurements without flattening the residual variation.
    fit = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    error = y - x @ fit
    mad = np.maximum(np.median(np.abs(error), axis=0) * 3, 0.03)
    norm = np.max(np.abs(error / mad).reshape(len(x), -1), axis=1)
    weight = np.minimum(1, 1.0 / np.maximum(norm, 0.01))
    return np.linalg.solve(
        x.T @ (x * weight[:, None]) + penalty,
        x.T @ (y * weight.reshape((-1,) + (1,) * (y.ndim - 1))),
    )


def fit_layout(observations_list):
    rows = [r for p in observations_list for r in p["glyphs"]]
    pairs = [r for p in observations_list for r in p["gaps"]]
    x = np.array([r["features"] for r in rows])
    y = np.array([r["target"] for r in rows])
    geom = ridge(x, y, 8.0)
    residual = y - x @ geom
    by_char = defaultdict(list)
    for row, delta in zip(rows, residual, strict=True):
        by_char[row["character"]].append(delta)
    corrections = {
        c: (np.median(d, axis=0) * len(d) / (10 + len(d))).tolist()
        for c, d in by_char.items()
    }
    adj = {}
    for prev, cur, d, e in zip(
        rows[:-1], rows[1:], residual[:-1], residual[1:], strict=True
    ):
        if cur["line"] == prev["line"] and cur["index"] == prev["index"] + 1:
            adj[cur["index"], id(cur)] = (float(d[:2].mean()), float(e[:2].mean()))
    values = np.array(list(adj.values()))
    rho = (
        np.corrcoef(values.T)[0, 1]
        if len(values) > 5 and min(values.std(0)) > 1e-6
        else 0.0
    )
    pitch = [
        abs(b[1] - a[1])
        for p in observations_list
        for a, b in pairwise(p["lines"])
        if b[0] == a[0] + 1 and 65.0 < abs(b[1] - a[1]) < 250.0
    ]
    slopes = [r[2] for p in observations_list for r in p["lines"]]
    gaps = (
        ridge(
            np.array([p["features"] for p in pairs]),
            np.array([p["optical_gap"] for p in pairs]),
            22.0,
        )
        if len(pairs) >= 12
        else None
    )
    return {
        "size_coefficients": geom.tolist(),
        "character_residuals": corrections,
        "gap_coefficients": gaps.tolist() if gaps is not None else None,
        "gap_median": float(np.median([p["optical_gap"] for p in pairs]))
        if pairs
        else 29.0,
        "rho": float(np.clip(rho, -0.5, 0.5)),
        "pitch": float(np.median(pitch)) if pitch else 130.0,
        "slope": float(np.clip(np.median(slopes), -0.04, 0.04)) if slopes else 0.0,
        "residual_size_sigma": float(
            np.clip(np.std(residual[:, :2].mean(1)), 0.02, 0.14)
        ),
        "glyph_count": len(rows),
        "pairs": len(pairs),
        "pages": len(observations_list),
    }


def learn_writer_layout(raw, pool):
    data = np.array([r["target"] for r in raw["glyphs"]])
    predicted = np.array([r["features"] for r in raw["glyphs"]]) @ np.array(
        pool["size_coefficients"]
    )
    stop = len(data) / (30 + len(data))
    difference = np.median(data - predicted, axis=0) * stop
    result = {
        **pool,
        "writer_residual": difference.tolist(),
        "writer_samples": len(data),
    }
    if len(raw["gaps"]) >= 8:
        fit = pool["gap_coefficients"]
        delta = (
            [
                p["optical_gap"] - float(np.array(p["features"]) @ fit)
                for p in raw["gaps"]
            ]
            if fit
            else []
        )
        result["writer_gap"] = (
            float(np.clip(np.median(delta) * len(delta) / (25 + len(delta)), -11, 11))
            if delta
            else 0.0
        )
    return result


def place(paths, entries, chars, model, seed, variation, direction):
    axis = int(direction == "vertical")
    rng = np.random.default_rng(seed)
    results = []
    readings = []
    last_line = -1
    ordinal = -1
    state = 0.0
    previous = None
    prev_entry = None
    raw_size = np.array(model["size_coefficients"])
    gap_weights = model["gap_coefficients"]
    for i, (shape, entry) in enumerate(zip(paths, entries, strict=True)):
        c, line, col = entry
        starts = line != last_line
        a = (
            entries[i - 1][0]
            if i and not starts and col == entries[i - 1][2] + 1
            else ""
        )
        b = (
            entries[i + 1][0]
            if i < len(entries) - 1 and entries[i + 1][1:] == (line, col + 1)
            else ""
        )
        fit = (
            features(c, a, b, chars) @ raw_size
            + np.asarray(model["character_residuals"].get(c, [0, 0, 0]))
            + np.asarray(model.get("writer_residual", [0, 0, 0]))
        )
        state = 0.0 if starts else state * model["rho"]
        state += (
            rng.normal() * model["residual_size_sigma"] * min(variation, 1.0) * 0.65
        )
        aim = 80.0 * np.exp(np.clip(fit[:2] + state * 0.25, -1.9, 0.45))
        box = bounds(cloud(shape, 28))
        ext = np.maximum(np.ptp(box, axis=0), 0.6)
        # Keep scan contours while allowing a limited learned width/height change.
        gains = aim / ext
        uniform = np.sqrt(np.prod(gains))
        gains = uniform * np.clip(gains / uniform, 0.77, 1.30)
        current = [(p - box.mean(0)) * gains for p in shape]
        points = cloud(current, 36)
        if starts:
            ordinal += 1
            part_origin = np.zeros(2)
            part_origin[axis] = 23.0 - points[:, axis].min() + col * 24
            part_origin[1 - axis] = (
                64.0
                + (1 if axis == 0 else -1) * ordinal * model["pitch"]
                + fit[2] * 80.0
            )
        else:
            blank = max(0, col - prev_entry[2] - 1)
            part_origin = previous.mean(0)
            part_origin[1 - axis] = (
                64.0
                + (1 if axis == 0 else -1) * ordinal * model["pitch"]
                + fit[2] * 80.0
            )
            part_origin[1 - axis] += np.clip(
                part_origin[axis] * model["slope"], -17, 17
            )
            optical, tight, n = optical_distance(previous, points + part_origin, axis)
            desired = (
                float(pair_features(prev_entry[0], c, chars) @ np.array(gap_weights))
                + model.get("writer_gap", 0.0)
                if gap_weights
                else model["gap_median"]
            )
            if prev_entry[0].isascii() and c.isascii() and not blank:
                desired = min(desired, 18.0)
            desired = np.clip(desired, 8, 56) + blank * 27
            part_origin[axis] += (
                max(desired - optical, 4.0 - tight) if n else desired - optical
            )
        positioned = [p + part_origin for p in current]
        if not starts:
            gap, low, n = optical_distance(previous, points + part_origin, axis)
            readings.append(
                {
                    "left": i - 1,
                    "right": i,
                    "optical_gap": gap,
                    "minimum": low,
                    "samples": n,
                }
            )
        previous = points + part_origin
        prev_entry = entry
        last_line = line
        results.append(positioned)
    return results, readings
