"""Compose logical cells, sampled ink, and pair clearance independently."""

import json
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np

from ..geometry import arc_samples
from ..phase25.common import category
from ..phase25.layout import optical_distance

MODES = {
    "bounds": "外接矩形",
    "fixed": "固定文字枠",
    "class": "文字種別の送り",
    "metrics": "字別の余白・重心",
    "optical": "前後の形状を考慮",
    "learned": "原稿から学習",
    "integrated": "Phase 9.0 統合配置",
}
CLASS_WIDTH = {
    "kanji": (0.99, 1.00),
    "hiragana": (0.90, 0.94),
    "katakana": (0.91, 0.94),
    "small": (0.70, 0.74),
    "punct": (0.51, 0.53),
    "bracket": (0.52, 0.61),
    "long": (0.90, 0.91),
    "digit": (0.63, 0.85),
    "latin": (0.66, 0.86),
    "symbol": (0.76, 0.84),
}
OPEN = "([｛「『【〈《〔（［"
CLOSE = ")]｝」』】〉》〕）］"
PUNCT = "、。，．・：；！？,.:;!?"
LEAD = CLOSE + PUNCT + "ーぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ"


@lru_cache(maxsize=1)
def learned():
    return json.loads(files(__package__).joinpath("layout-model.json").read_text())


def kind(char):
    if char in OPEN + CLOSE:
        return "bracket"
    if char in PUNCT:
        return "punct"
    if char in "ー―─":
        return "long"
    value = category(char)
    return (
        "symbol"
        if value == "kanji" and unicodedata.category(char)[0] in "PS"
        else value
    )


@dataclass
class Cell:
    slot: dict
    paths: list
    lo: np.ndarray
    hi: np.ndarray
    points: np.ndarray | None
    centroid: np.ndarray
    origin: np.ndarray
    advance: float
    whitespace: float
    phrase: bool
    offset: np.ndarray
    letter_gap: float
    anchor: float = 0.0


def weighted_centroid(paths, default):
    mass = np.zeros(2)
    length = 0.0
    for curve in paths:
        xy = arc_samples(curve, 22)
        steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        mass += ((xy[1:] + xy[:-1]) * 0.5 * steps[:, None]).sum(0)
        length += steps.sum()
    return mass / length if length else default


def cell_for(slot, geometry, cfg, mode, spaces, phrase, offset):
    paths, lo, hi, points = geometry
    axis = int(cfg["direction"] == "vertical")
    cross = 1 - axis
    em = cfg["size"]
    char = slot["character"]
    group = kind(char)
    width = CLASS_WIDTH[group][axis]
    center = weighted_centroid(paths, (hi + lo) * 0.5)
    origin = np.full(2, em * 0.5)
    advance = em if mode == "fixed" else width * em
    if mode not in {"fixed", "class"}:
        # An undersized ink footprint changes the bearing more than the advance.
        span = (hi[axis] - lo[axis]) / em
        blend = 0.16 if group in {"kanji", "hiragana", "katakana", "long"} else 0.31
        advance += em * np.clip(blend * (span - 0.71), -0.085, 0.105)
        origin[axis] += (
            np.clip(center[axis] - origin[axis], -0.21 * em, 0.21 * em) * 0.55
        )
        origin[cross] += (
            np.clip(center[cross] - origin[cross], -0.19 * em, 0.19 * em) * 0.27
        )
    if mode != "fixed" and group in {"punct", "bracket", "small"}:
        # A vertical comma belongs at the upper right of its cell.
        # Bracket and punctuation positioning is deterministic in each direction.
        target = {
            "punct": ((0.32, 0.76), (0.76, 0.35)),
            "small": ((0.48, 0.63), (0.61, 0.47)),
            "bracket": (
                (0.58 if char in OPEN else 0.42, 0.5),
                (0.5, 0.57 if char in OPEN else 0.43),
            ),
        }[group][axis]
        origin = center - (np.asarray(target) - 0.5) * em
    if mode in {"learned", "integrated"}:
        data = learned()["directions"][cfg["direction"]]
        sample = data["characters"].get(char, data["classes"].get(group, {}))
        # Ink-centroid spacings calibrate offsets. Preserve usable limits for rare marks.
        gain = 0.66 if mode == "integrated" else 1.0
        advance += em * gain * sample.get("advance_delta", 0.0)
        if group not in {"punct", "bracket", "small"}:
            origin[cross] -= em * gain * sample.get("baseline", 0.0)
    return Cell(
        slot,
        paths,
        lo,
        hi,
        points,
        center,
        origin,
        float(advance),
        spaces * em * 0.38,
        phrase,
        np.asarray(offset),
        cfg["letter_gap"],
    )


def place_after(previous, cell, cfg, mode):
    axis = int(cfg["direction"] == "vertical")
    em = cfg["size"]
    if previous is None:
        cell.anchor = (
            max(cell.advance / 2, cell.origin[axis] - cell.lo[axis]) + cell.whitespace
        )
        return
    gap = cell.letter_gap
    if kind(cell.slot["character"]) in {"punct", "bracket"} and mode != "fixed":
        gap *= 0.60
    spacing = (previous.advance + cell.advance) / 2 + gap
    if mode in {"learned", "integrated"}:
        lookup = learned()["directions"][cfg["direction"]]["pairs"]
        key = kind(previous.slot["character"]) + "/" + kind(cell.slot["character"])
        spacing += em * lookup.get(key, 0.0) * (0.60 if mode == "integrated" else 1.0)
    if (
        mode in {"optical", "integrated"}
        and previous.points is not None
        and cell.points is not None
    ):
        prev_ink = previous.points - previous.origin
        next_ink = cell.points - cell.origin
        apparent, tight, shared = optical_distance(
            prev_ink, next_ink, axis, strip=0.055 * em
        )
        if shared:
            desired = 0.14 * em + 0.62 * gap
            correction = np.clip(
                (desired - apparent - spacing) * 0.43, -0.105 * em, 0.14 * em
            )
            spacing = max(spacing + correction, 0.05 * em + 0.40 * gap - tight)
    # Keep the hard extent of near neighbors from encroaching into one another.
    # Collision diagnostics run separately and include deliberate user offsets.
    floor = (previous.hi[axis] - previous.origin[axis]) - (
        cell.lo[axis] - cell.origin[axis]
    )
    if mode != "fixed":
        spacing = max(spacing, floor + min(0.55, max(0.13, 0.35 * gap)))
    if cell.phrase:
        spacing += cfg["phrase_gap"]
    cell.anchor = previous.anchor + spacing + cell.whitespace


def end(cell, axis):
    return cell.anchor + max(cell.advance * 0.5, cell.hi[axis] - cell.origin[axis])


def write_line(
    staged,
    cfg,
    starts,
    limits,
    capacity,
    geometry_fn,
    placements,
    mode,
    current_row,
    current_page,
    next_row,
    check,
):
    axis = int(cfg["direction"] == "vertical")
    em = cfg["size"]
    pitch = em + cfg["line_gap"]
    buffer = []

    def begin(cell):
        place_after(None, cell, cfg, mode)
        cell.anchor -= min(cell.whitespace, max(0.0, end(cell, axis) - capacity))

    def flush(cells):
        row = current_row()
        baseline = (
            limits[0] - em / 2 - row * pitch
            if axis
            else starts[1] + em / 2 + row * pitch
        )
        for i, cell in enumerate(cells):
            reference = np.empty(2)
            reference[axis] = starts[axis] + cell.anchor
            reference[1 - axis] = baseline
            move = reference - cell.origin + cell.offset
            box = [*(cell.lo + move).round(5), *(cell.hi + move).round(5)]
            logical_lo, logical_hi = reference - em / 2, reference + em / 2
            logical_lo[axis] = reference[axis] - cell.advance / 2
            logical_hi[axis] = reference[axis] + cell.advance / 2
            logical_lo += cell.offset
            logical_hi += cell.offset
            strokes = [
                {**stroke, "cubics": ((p + move) * 10).round(5).tolist()}
                for p, stroke in zip(cell.paths, cell.slot["strokes"], strict=True)
            ]
            adv_to_next = (
                cells[i + 1].anchor - cell.anchor if i + 1 < len(cells) else None
            )
            current_page().append(
                {
                    **cell.slot,
                    "strokes": strokes,
                    "local": cell.slot["strokes"],
                    "box_mm": box,
                    "line": row + 1,
                    "placement": {
                        "cell_mm": [*logical_lo.round(5), *logical_hi.round(5)],
                        "origin_mm": (reference + cell.offset).round(5).tolist(),
                        "centroid_mm": (cell.centroid + move).round(5).tolist(),
                        "advance_mm": round(cell.advance, 5),
                        "next_origin_gap_mm": None
                        if adv_to_next is None
                        else round(
                            adv_to_next + cells[i + 1].offset[axis] - cell.offset[axis],
                            5,
                        ),
                        "bearings_mm": [
                            round(box[axis] - logical_lo[axis], 5),
                            round(logical_hi[axis] - box[axis + 2], 5),
                        ],
                        "offset_mm": cell.offset.tolist(),
                    },
                }
            )

    prior = -1
    previous_char = ""
    for index, (slot, position, phrase) in enumerate(staged):
        check()
        char = slot["character"]
        override = placements.get(str(slot["index"]), {})
        offset = override["xy_mm"] if override.get("character") == char else [0.0, 0.0]
        cell = cell_for(
            slot,
            geometry_fn(slot, cfg),
            cfg,
            mode,
            max(0, position - prior - 1),
            phrase,
            offset,
        )
        prior = position
        if buffer:
            place_after(buffer[-1], cell, cfg, mode)
        else:
            begin(cell)
        if buffer and end(cell, axis) > capacity:
            # Move a short compatible group instead of starting a line with a mark
            # or ending it with an opening bracket. Fit to paper still takes priority.
            cut = len(buffer)
            tail, head = previous_char, char
            while cut > 1 and (head in LEAD or tail in OPEN):
                cut -= 1
                head = buffer[cut].slot["character"]
                tail = buffer[cut - 1].slot["character"]
            tail_count = len(staged) - index + len(buffer) - cut
            if cfg.get("_balance_short_tail") and tail_count <= 2 and cut >= 7:
                cut -= 4 - tail_count
                while cut > 1 and (buffer[cut].slot["character"] in LEAD
                                   or buffer[cut - 1].slot["character"] in OPEN):
                    cut -= 1
            follow = buffer[cut:]
            flush(buffer[:cut])
            next_row()
            buffer = []
            for carried in follow:
                if buffer:
                    place_after(buffer[-1], carried, cfg, mode)
                else:
                    begin(carried)
                buffer.append(carried)
            if buffer:
                place_after(buffer[-1], cell, cfg, mode)
            else:
                begin(cell)
            if buffer and end(cell, axis) > capacity:
                flush(buffer)
                next_row()
                buffer = []
                begin(cell)
        buffer.append(cell)
        previous_char = char
    if buffer:
        flush(buffer)
