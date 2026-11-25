"""Image-only recognition evidence and competing cuts of each detected line."""

from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d, label
from scipy.special import softmax
from yaml import safe_load

from ..data import digest, read_json, write_json
from ..phase24.ocr import lines, normalize, segment
from ..phase31.corpus import Page

SIZES = {30: "rec-weights30", 50: "rec-weights50", 100: "rec-weights"}


class Recognizer:
    def __init__(self, study):
        from parseq import PARSEQ

        alphabet = safe_load((study.src / "config/NDLmoji.yaml").read_text())["model"][
            "charset_train"
        ]
        self.alphabet = ["", *alphabet]
        self.models = {
            n: PARSEQ(str(study.weights[key]), list(alphabet), device="cpu")
            for n, key in SIZES.items()
        }
        self.k = study.spec["top_k"]

    def logits(self, image, size):
        engine = self.models[size]
        tensor = engine.preprocess(image)
        return softmax(
            engine.session.run(engine.output_names, {engine.input_names[0]: tensor})[0][
                0
            ],
            axis=-1,
        )

    def top(self, probabilities):
        result = {}
        for i in np.argsort(-probabilities, kind="stable")[: self.k * 2]:
            char = normalize(self.alphabet[i])
            if len(char) == 1 and char not in result:
                result[char] = float(probabilities[i])
            if len(result) >= self.k:
                break
        return result

    def line(self, image, expected):
        for size in self.models:
            vector = self.logits(image, size)
            indices = np.argmax(vector, axis=1)
            stop = next((i for i, v in enumerate(indices) if v == 0), len(indices))
            steps = [
                (i, normalize(self.alphabet[v])) for i, v in enumerate(indices[:stop])
            ]
            if "".join(s for _, s in steps) == expected and all(
                len(s) <= 1 for _, s in steps
            ):
                return [
                    self.top(vector[i]) | {s: float(vector[i, indices[i]])}
                    for i, s in steps
                    if s
                ], size
        return [{} for _ in expected], None

    def crop(self, image):
        h, w = image.shape[:2]
        pad = max(4, round(max(h, w) * 0.14))
        width = max(w + 2 * pad, round((h + 2 * pad) * 1.8))
        canvas = np.full((h + 2 * pad, width, 3), 255, dtype=np.uint8)
        canvas[pad : pad + h, pad : pad + w] = image
        vector = self.logits(canvas, 30)
        return self.top(vector[0]), float(vector[1, 0])


def cut_lattice(mask, line, text, vertical, variants):
    """Use foreground centers, connected components, and boundary valleys in page pixels."""
    legacy = segment(mask, line, text, vertical)
    if len(legacy) != len(text) or not text:
        return [], []
    axis = int(vertical)
    x0, y0, x1, y1 = line
    native = mask[y0:y1, x0:x1]
    oriented = native.T if vertical else native
    origin = line[axis]
    length = oriented.shape[1]
    left = np.array([r["box"][axis] - origin for r in legacy])
    right = np.array([r["box"][axis + 2] - origin for r in legacy])
    cuts = [
        int(left[0]),
        *[int((a + b) / 2) for a, b in zip(right[:-1], left[1:], strict=True)],
        int(right[-1]),
    ]
    projection = gaussian_filter1d(oriented.sum(0).astype(float), 0.8)
    scale = max(1, float(np.quantile(projection, 0.85)))
    comps, n = label(oriented)
    xpos = np.indices(oriented.shape)[1]
    components = []
    for idx in range(1, n + 1):
        points = xpos[comps == idx]
        if len(points) >= 5:
            components.append(
                (
                    int(points.min()),
                    int(points.max()),
                    float(points.mean()),
                    len(points),
                )
            )
    typical = max(3, float(np.median(np.diff(cuts))))
    meaningful = [a for a in components if a[1] - a[0] <= 1.75 * typical]

    def cut_cost(p):
        if p <= 0 or p >= length:
            return 0.0
        bridge = np.count_nonzero(oriented[:, p - 1] & oriented[:, p]) / scale
        touched = sum(np.sqrt(count) for a, b, _, count in meaningful if a < p <= b)
        return float(
            0.52 * bridge
            + 0.32 * (projection[p] + projection[p - 1]) / (2 * scale)
            + 0.045 * touched
        )

    grid = [[cuts[0]]]
    for i, p in enumerate(cuts[1:-1], 1):
        radius = max(
            2, round(min(typical * 0.30, max(3, (cuts[i + 1] - cuts[i - 1]) * 0.20)))
        )
        lo = max(cuts[i - 1] + 1, p - radius)
        hi = min(cuts[i + 1] - 1, p + radius)
        # Midpoints of neighboring ink-weighted centers are candidates even on a shallow valley.
        previous = oriented[:, cuts[i - 1] : p].sum(0)
        following = oriented[:, p : cuts[i + 1]].sum(0)
        center = p
        if previous.sum() and following.sum():
            a = np.average(np.arange(cuts[i - 1], p), weights=previous)
            b = np.average(np.arange(p, cuts[i + 1]), weights=following)
            center = round((a + b) / 2)
        ranked = sorted(
            range(lo, hi + 1),
            key=lambda q: (
                cut_cost(q)
                + 0.10 * abs(q - p) / radius
                + 0.04 * abs(q - center) / radius,
                abs(q - p),
                q,
            ),
        )
        selected = [p]
        for q in ranked:
            if all(abs(q - r) >= max(1, radius // 4) for r in selected):
                selected.append(q)
            if len(selected) >= variants + 1:
                break
        grid.append(sorted(selected))
    grid.append([cuts[-1]])
    positions = []
    for i, char in enumerate(text):
        rows = []
        old = max(cuts[i + 1] - cuts[i], 2)
        for a in grid[i]:
            for b in grid[i + 1]:
                if b - a < max(2, 0.50 * old) or b - a > 1.64 * old + 2:
                    continue
                patch = oriented[:, a:b]
                coords = np.argwhere(patch)
                baseline = a == cuts[i] and b == cuts[i + 1]
                if not len(coords) and not baseline:
                    continue
                if baseline:
                    box = legacy[i]["box"]
                else:
                    lo = coords.min(0)
                    hi = coords.max(0) + 1
                    box = (
                        [
                            x0 + int(lo[0]),
                            y0 + a + int(lo[1]),
                            x0 + int(hi[0]),
                            y0 + a + int(hi[1]),
                        ]
                        if vertical
                        else [
                            x0 + a + int(lo[1]),
                            y0 + int(lo[0]),
                            x0 + a + int(hi[1]),
                            y0 + int(hi[0]),
                        ]
                    )
                center_cost = 0.0
                if len(coords):
                    column = coords[:, 1].mean()
                    center_cost = abs(float(column) - (b - a - 1) * 0.5) / max(b - a, 1)
                width_cost = abs((b - a) - old) / old
                # Penalize partial inclusion of a medium component and over-wide slices.
                partial = sum(
                    1
                    for c, d, center, count in meaningful
                    if a <= center < b and (c < a or d >= b)
                )
                geometry = (
                    (cut_cost(b) if i < len(text) - 1 else 0)
                    + 0.18 * width_cost
                    + 0.15 * center_cost
                    + 0.09 * partial
                )
                rows.append(
                    {
                        "a": a,
                        "b": b,
                        "box": box,
                        "geometry": float(geometry),
                        "cut": cut_cost(b) if i < len(text) - 1 else 0.0,
                        "baseline": baseline,
                    }
                )
        positions.append(rows)
    return legacy, positions


def prepare_evidence(study, pair):
    recog = None
    for p in study.audit.known_pages():
        path = study.out / "evidence" / f"{p}.json"
        signature = {
            "settings": digest(study.path),
            "ocr": pair["signature"],
            "implementation": 3,
        }
        if path.is_file() and read_json(path)["signature"] == signature:
            continue
        if recog is None:
            recog = Recognizer(study)
        start = perf_counter()
        page = Page(study.audit, p)
        image = np.asarray(page.working.convert("RGB"))
        vertical, detected = lines(pair["modes"]["B"]["pages"][p], page.working.size)

        @lru_cache(maxsize=2048)
        def crop(box, recog=recog, image=image):
            x, y, r, b = box
            return recog.crop(image[y:b, x:r])

        output = []
        for identity, item in enumerate(detected):
            x, y, r, b = item["box"]
            text = item["text"]
            ranks, capacity = recog.line(image[y:b, x:r], text)
            legacy, lattice = cut_lattice(
                page.clean, item["box"], text, vertical, study.spec["proposals"]
            )
            for slot, edges in enumerate(lattice):
                for edge in edges:
                    edge["crop_scores"], edge["single_score"] = crop(tuple(edge["box"]))
            output.append(
                {
                    **item,
                    "line": identity,
                    "ranks": ranks,
                    "parseq_capacity": capacity,
                    "legacy": legacy,
                    "lattice": lattice,
                }
            )
        result = {
            "signature": signature,
            "seconds": perf_counter() - start,
            "writer": page.source["writer"],
            "vertical": vertical,
            "lines": output,
            "working_size": list(page.working.size),
        }
        write_json(path, result)
        print(
            f"Evidence {p}: {sum(len(r['text']) for r in output)} symbols, {result['seconds']:.1f}s",
            flush=True,
        )
