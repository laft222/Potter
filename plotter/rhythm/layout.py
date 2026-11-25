"""Apply geometry and typography independently to already ordered glyphs."""

import unicodedata
from copy import deepcopy
from itertools import pairwise

import numpy as np
from scipy.spatial import cKDTree

from ..geometry import arc_samples
from ..natural_hand.generate import ALIASES
from ..phase12.curves import warp_stroke
from ..phase25.common import category
from ..phase25.layout import optical_distance
from .model import generate

STYLE = {
    # rotation degrees, shear, curvature pull, terminal lift, size variation, gap bias, line motion
    "clear": (0.1, 0.0, 0.85, 0.7, 0.75, 0.5, 0.80),
    "round": (-1.4, 0.015, 2.2, -0.45, 1.05, 2.3, 1.0),
    "brisk": (-3.9, 0.050, -0.48, 1.8, 1.05, -1.6, 1.17),
}
STAGES = (
    "current",
    "uniform",
    "tilt",
    "size",
    "spacing",
    "full",
    "compact",
    "balanced",
    "excess",
)
KIND_SIZE = {
    "kanji": 1.0,
    "hiragana": 0.94,
    "katakana": 0.95,
    "small": 0.91,
    "digit": 0.94,
    "latin": 0.94,
    "punct": 1.0,
}
EM = 80.0


def points(paths, samples=26):
    return np.concatenate([arc_samples(p, samples) for p in paths])


def affine(paths, center, *, angle, shear, scale):
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    skew = np.array([[1.0, shear], [0.0, 1.0]])
    return [(p - center) @ (rotation @ skew).T * scale + center for p in paths]


def style_paths(paths, bend, lift, amount):
    clouds = [arc_samples(p, 28) for p in paths]
    result = []
    for i, p in enumerate(paths):
        xy = clouds[i]
        d = xy[-1] - xy[0]
        span = np.linalg.norm(d)
        dist = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        if span < 8 or dist < 15:
            result.append(p)
            continue
        normal = d[::-1] * [-1, 1] / span
        field = np.sin(np.linspace(0, np.pi, 6))[:, None] * normal * amount * bend
        other = [v for j, v in enumerate(clouds) if j != i]
        if other:
            near = cKDTree(np.concatenate(other))
            clearance = near.query(xy)[0]
            ends = clearance[-1] > 7
            # Soften edits near crossings and joins, while leaving isolated terminals free.
            gains = np.clip(
                clearance[np.round(np.linspace(0, len(xy) - 1, 6)).astype(int)] / 8,
                0.15,
                1,
            )
            field *= gains[:, None]
        else:
            ends = True
        if ends and span > 19:
            field[-2:] += np.array([0.35, 1.0])[:, None] * normal * lift * amount
        result.append(warp_stroke(p, np.zeros(6), field))
    return result


def shape_gap(left, right, axis, target, minimum):
    measured, tight, strips = optical_distance(left, right, axis, strip=5.0)
    critical = minimum - tight
    delta = max(critical, target - measured) if strips else target - measured
    # Handle vertically offset neighbors for which a strip comparison is undersampled.
    if np.min(left[:, 1 - axis]) <= np.max(right[:, 1 - axis]) and np.min(
        right[:, 1 - axis]
    ) <= np.max(left[:, 1 - axis]):
        d = cKDTree(left).query(right + np.eye(2)[axis] * delta)[0].min()
        if d < minimum:
            box = float(left[:, axis].max() - right[:, axis].min())
            delta = max(delta, box + minimum)
    return float(delta)


def compose(
    document,
    model,
    stage="full",
    *,
    mode=None,
    amount=1.0,
    rotation=1.0,
    shear=1.0,
    local=1.0,
):
    if stage not in STAGES or not np.isfinite([amount, rotation, shear, local]).all():
        raise ValueError("Invalid rhythm configuration")
    if stage == "current":
        return deepcopy(document)
    direction = document["direction"]
    axis = int(direction == "vertical")
    cross = 1 - axis
    profile = model["profiles"][direction]
    mode = mode or model["selection"][direction]
    style = document["style"]
    rotation0, shear0, bend, lift, size_gain, gap_bias, flow = STYLE[style]
    strength = amount * (3.5 if stage == "excess" else 1.0)
    text = (
        unicodedata.normalize("NFC", document["text"]).translate(ALIASES).splitlines()
    )
    rng = np.random.default_rng(document["seed"] ^ 37127)
    out = deepcopy(document)
    out["rhythm"] = {
        "stage": stage,
        "mode": mode,
        "amount": amount,
        "rotation": rotation,
        "shear": shear,
        "local": local,
    }
    new_baseline = 0.0
    paper = []
    pitch_center = float(np.clip(profile["pitch"] * EM, 115, 139 if axis else 143))
    pitch_spread = float(np.clip(profile["pitch_sd"] * EM * 0.1, 2.5, 8.0))
    for row, line in enumerate(text, 1):
        entries = [g for g in out["glyphs"] if g["line"] == row]
        if not entries:
            new_baseline += 127 * (1 - 2 * axis)
            continue
        slots = [n for n, c in enumerate(line) if not c.isspace()]
        spaces = [slots[0]] + [b - a - 1 for a, b in pairwise(slots)]
        signals = generate(len(entries), mode, profile, rng)
        # Samples are aligned to glyph positions, independent of cubic path counts.
        line_slope = (
            float(np.clip(rng.normal() * profile["slope_sd"] * 1.05, -0.041, 0.041))
            * strength
            * flow
        )
        indent = (
            float(np.clip(rng.normal() * profile["indent_sd"] * 19, -15, 15))
            * strength
            * flow
        )
        pitch = float(
            np.clip(pitch_center + rng.normal() * pitch_spread * strength, 112, 147)
        )
        anchor = None
        previous = None
        previous_width = 0.0
        previous_kind = None
        previous_character = None
        previous_origin = None
        balanced = stage == "balanced"
        yvalues = []
        start = None
        old_cross = (row - 1) * (124.0 if not axis else -118.0)
        if stage not in {"full", "compact", "balanced", "excess"}:
            line_slope = indent = 0.0
            new_baseline = old_cross
        for i, (g, spaces_before) in enumerate(zip(entries, spaces, strict=True)):
            ch = g["character"]
            kind = category(ch)
            paths = [np.asarray(s["cubics"]) for s in g["strokes"]]
            original = points(paths, 20)
            center = (original.min(0) + original.max(0)) / 2
            if anchor is None:
                anchor = float(center[axis])
            size, lean, offset, gap = signals[i]
            gain = (
                (0.65 if axis or kind in {"latin", "digit"} else 0.83)
                if balanced
                else 1.0
            )

            if stage == "uniform":
                paths = [
                    p
                    + np.eye(2)[axis]
                    * (anchor + i * 94 + sum(spaces[: i + 1]) * 36 - center[axis])
                    for p in paths
                ]
            else:
                if kind != "punct":
                    deg = (
                        (rotation0 + np.clip(lean / 0.065, -2, 2) * 2.7)
                        * strength
                        * rotation
                        * gain
                    )
                    sk = (
                        (shear0 + np.clip(lean, -0.12, 0.12) * 0.38)
                        * strength
                        * shear
                        * gain
                    )
                    k = 1.0
                    if stage != "tilt":
                        ratio = np.exp(
                            profile["size"].get(kind, profile["size"]["kanji"])
                            - profile["size"]["kanji"]
                        )
                        desired = np.clip(
                            0.62 * KIND_SIZE[kind] + 0.38 * ratio, 0.82, 1.12
                        )
                        k = (
                            1
                            + (desired - 1) * amount * gain
                            + np.clip(size, -0.22, 0.22)
                            * 0.40
                            * strength
                            * size_gain
                            * gain
                        )
                        k = np.clip(k, 0.66, 1.42)
                    paths = affine(
                        paths, center, angle=np.deg2rad(deg), shear=sk, scale=k
                    )
                    if (
                        stage in {"spacing", "full", "compact", "balanced", "excess"}
                        and local
                    ):
                        paths = style_paths(paths, bend, lift, strength * local * gain)
                cloud = points(paths)
                if stage in {"spacing", "full", "compact", "balanced", "excess"}:
                    width = max(max(s["width"]) for s in g["strokes"])
                    if stage in {"full", "compact", "balanced", "excess"}:
                        off = (
                            float(np.clip(offset * EM * 0.45, -10, 10))
                            * strength
                            * flow
                        )
                        off *= gain
                        if kind == "punct":
                            off *= 0.35
                        if not axis and kind in {"small", "latin", "digit"}:
                            off += 2.0 * amount
                        # Use projected position so the slope follows actual advances.
                        estimated = (
                            i * 91.0
                            if previous is None
                            else previous[:, axis].mean() - anchor + 90.0
                        )
                        cross_shift = (
                            (new_baseline - old_cross) + line_slope * estimated + off
                        )
                        paths = [p + np.eye(2)[cross] * cross_shift for p in paths]
                        cloud[:, cross] += cross_shift
                    if previous is None:
                        delta = indent
                    else:
                        if stage == "compact":
                            base = np.clip(profile["gap"] * EM, 8.0, 20.0)
                            target = (
                                base
                                + gap_bias
                                + float(np.clip(gap * EM * 0.44, -9.0, 9.0)) * strength
                            )
                            if kind == "punct":
                                target *= 0.69
                        else:
                            base = np.clip(0.85 * profile["gap"] * EM + 8, 13.5, 22.0)
                            target = (
                                base
                                + gap_bias
                                + float(np.clip(gap * EM * 0.36, -6.0, 6.0)) * strength
                            )
                            if axis:
                                target += 2.5
                            if kind == "punct" and ch in "。、":
                                target *= 0.67
                            elif previous_character in "、。：":
                                target += 5.5
                            elif previous_kind != kind and {kind, previous_kind} & {
                                "digit",
                                "latin",
                            }:
                                target += 3.2
                        if spaces_before:
                            target += min(spaces_before, 6) * 24.0
                        delta = shape_gap(
                            previous,
                            cloud,
                            axis,
                            max(5.0, target),
                            0.5 * (previous_width + width) + 2.7,
                        )
                    if previous is not None and balanced:
                        old_step = original[:, axis].mean() - previous_origin
                        proposed_step = (
                            cloud[:, axis].mean() + delta - previous[:, axis].mean()
                        )
                        preserve = (
                            0.77
                            if axis or {previous_kind, kind} & {"digit", "latin"}
                            else 0.39
                        )
                        delta += preserve * (old_step - proposed_step)
                        # Preserve optical clearance even when old centers are reused.
                        optical = shape_gap(
                            previous,
                            cloud,
                            axis,
                            5.0,
                            0.5 * (previous_width + width) + 2.7,
                        )
                        delta = max(delta, optical)
                    if previous is not None and stage != "compact":
                        visual_floor = 2.0 if ch in "。、" else 4.5
                        if axis:
                            visual_floor += 1.0
                        delta = max(
                            delta,
                            float(
                                previous[:, axis].max()
                                - cloud[:, axis].min()
                                + visual_floor
                            ),
                        )
                    paths = [p + np.eye(2)[axis] * delta for p in paths]
                    cloud[:, axis] += delta
                    previous = cloud
                    previous_width = width
                    previous_kind = kind
                    previous_character = ch
                    previous_origin = original[:, axis].mean()
            placed = points(paths, 12)
            if start is None:
                start = float(placed[:, axis].min())
            yvalues.append(float(placed[:, cross].mean()))
            for stroke, path in zip(g["strokes"], paths, strict=True):
                stroke["cubics"] = path.round(5).tolist()
        paper.append(
            {
                "line": row,
                "start": start,
                "baseline": new_baseline,
                "slope": line_slope,
                "pitch": pitch,
                "cross_center": float(np.mean(yvalues)),
            }
        )
        new_baseline += pitch * (1 - 2 * axis)
    out["lines"] = paper
    return out
