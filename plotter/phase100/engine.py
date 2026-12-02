"""Studio adapter for the measured bank and the fitted condition decoders."""

import json
from hashlib import sha256

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import erf

from ..designed_hand.page import record
from ..geometry import arc_samples
from ..observed_hand.corpus import clean, resample
from ..phase23.geometry import polyline
from ..phase80.plan import build
from ..phase81.shape import cadence
from ..studio.layout import Phase90
from .data import POINTS, STROKES, normalized

METHODS = {
    "direct": "実測の折れ線",
    "vector": "実測の曲線化",
    "content": "文字条件付き",
    "neural": "文字・書体条件付き",
}
WRITERS = {
    "lod-1": "Stroke LOD 1",
    "lod-2": "Stroke LOD 2",
    "japanese-native1": "Tegaki native1（実測のみ）",
    "japanese-learner1": "Tegaki learner1（実測のみ）",
}


def vector(path, smooth):
    points = clean(path)
    if len(points) == 1:
        return np.repeat(points[:, None, :], 4, axis=1)
    exact = polyline(points)
    if not smooth or len(points) < 5:
        return exact
    station = resample(points, min(45, max(9, len(points) // 2)))
    fitted = polyline(station, smooth=True)
    a, b = arc_samples(exact, 92), arc_samples(fitted, 92)
    grid = cdist(a, b)
    return fitted if max(grid.min(0).max(), grid.min(1).max()) <= 0.028 else exact


def predict(model, embedding, style):
    x = model["embedding.weight"][embedding]
    if style is not None:
        x = np.r_[x, style]
    for index in (0, 2, 4):
        x = model[f"decoder.{index}.weight"] @ x + model[f"decoder.{index}.bias"]
        if index != 4:
            x = x * 0.5 * (1 + erf(x / np.sqrt(2)))
    length = STROKES * POINTS * 2
    return x[:length].reshape(STROKES, POINTS, 2)[: int(np.argmax(x[length:])) + 1]


class Phase100(Phase90):
    def __init__(self, reference, model_path):
        super().__init__(reference)
        raw = model_path.read_bytes()
        pack = json.loads(raw)
        if pack["schema"] != "potter-phase100/1":
            raise ValueError("Unexpected Phase 10.0 model schema")
        self.version = "phase10.0-studio/1-" + sha256(raw).hexdigest()
        self.charset = pack["charset"]
        self.bank = pack["bank"]
        self.styles = pack["styles"]
        self.weights = {
            k: {n: np.asarray(v, dtype=np.float32) for n, v in m.items()}
            for k, m in pack["model"].items()
        }
        self.provenance = reference.source

    def choose(self, char, settings):
        method = settings["phase100_method"]
        writer = settings["phase100_writer"]
        if method in {"direct", "vector"}:
            options = self.bank.get(writer, {}).get(char, [])
            if not options:
                return None
            i = int(settings["phase100_variant"])
            current = options[i % len(options)]
            points = normalized([np.asarray(p) for p in current["paths"]])
            return points, {
                "source": current["source"],
                "sample": current["id"],
                "candidate": i % len(options) + 1,
                "candidates": len(options),
                "order": "observed",
            }
        if char not in self.charset or (
            method == "neural" and writer not in self.styles
        ):
            return None
        fitted = predict(
            self.weights["F" if method == "neural" else "E"],
            self.charset[char],
            self.styles.get(writer) if method == "neural" else None,
        )
        if not np.isfinite(fitted).all() or np.abs(fitted).max() > 0.72:
            return None
        return fitted, {"source": "Phase 10.0 neural XY", "order": "generated"}

    def shape_line(self, line, settings, edited, offset, check):
        phrase = self.boundaries(line, settings["parser"]) if line.strip() else set()
        fixed = settings | {"shape_mode": "fixed"}
        method = settings["phase100_method"]
        for slot in super().shape_line(line, fixed, edited, offset, check):
            info = {
                "requested": method,
                "base": slot["source"],
                "trained_label": slot["character"] in self.charset,
                "writer": settings["phase100_writer"] if method != "content" else None,
            }
            choice = (
                self.choose(slot["character"], settings)
                if slot["alt"] == "hand" and slot["source"] != "edited"
                else None
            )
            if choice is None:
                reason = (
                    "explicit-alternative"
                    if slot["alt"] != "hand" or slot["source"] == "edited"
                    else "coverage-or-style"
                )
                yield {
                    **slot,
                    "source_study": info | {"fallback": reason, "engine": "phase10.0"},
                }
                continue
            points, provenance = choice
            strokes = [
                {
                    **record(
                        vector(p, method == "vector") * 80 + 50, 0, j, "", uniform=True
                    ),
                    "part": 0,
                }
                for j, p in enumerate(points, 1)
            ]
            part = [{"name": "", "role": "", "authored": False}]
            start = slot["index"] - offset in phrase
            row = {
                **slot,
                "source": provenance["source"],
                "strokes": strokes,
                "expected": part,
                "components": part,
                "component_decisions": [],
                "source_split": False,
                "pace_factor": cadence(slot, start),
                "phrase_start": start,
            }
            yield {
                **build(row, (), settings, geometry=False),
                "source_study": info | provenance | {"engine": "phase10.0"},
            }
