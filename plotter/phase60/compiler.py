"""Translate Phase 4.0 centerlines to an inert, machine-coordinate G-code representation."""

import itertools
import math

import numpy as np

from ..phase14.geometry import cumulative, distance_to_segment
from ..phase40.motion import Settings, motion
from .kinematics import Block, axis_limit
from .protocol import HEADER, profile_sha

MODES = ("fixed", "stroke", "continuous", "response")
MAX_SAMPLES = 250_000


def track_for(data):
    if not isinstance(data, dict):
        raise TypeError("字形またはMotion JSONを指定してください。")
    if data.get("schema") == "potter-writing-motion/1":
        return data
    if not isinstance(data.get("glyphs"), list):
        raise TypeError("Phase 5.0の字形JSONまたはPhase 4.0のMotion JSONが必要です。")
    return motion(data, Settings(mm_per_unit=data.get("mm_per_unit", 0.1)))


def contacts(track):
    events = track.get("events")
    if not isinstance(events, list) or not events or len(events) > 24_000:
        raise ValueError("Motion JSONに有効な運筆イベントがありません。")
    samples = 0
    previous = None
    for event in events:
        mode = event["state"]
        source = event["samples"]
        t = np.asarray(source["t_s"], dtype=float)
        xy = np.asarray(source["xy_mm"], dtype=float)
        p = np.asarray(source["pressure_rel"], dtype=float)
        samples += len(t)
        if (
            len(t) < 2
            or samples > MAX_SAMPLES
            or xy.shape != (len(t), 2)
            or p.shape != t.shape
            or t.ndim != 1
            or not np.isfinite(np.c_[xy, t, p]).all()
            or np.any(np.abs(xy) > 2000)
            or np.any(np.diff(t) <= 0)
            or np.any((p < 0) | (p > 1))
            or mode not in ("contact", "pen_up")
            or t[0] < 0
            or t[-1] > 100_000
        ):
            raise ValueError(
                "Motion JSONの時刻・座標・相対筆圧が不正か上限を超えています。"
            )
        if previous is not None:
            end, instant = previous
            if abs(instant - t[0]) > 1e-6 or np.linalg.norm(end - xy[0]) > 0.0001:
                raise ValueError("Motion JSONのイベント境界が連続していません。")
        if mode == "pen_up" and np.any(p):
            raise ValueError("離筆イベントに筆圧が指定されています。")
        previous = xy[-1], t[-1]
        if mode == "contact":
            yield t, xy, p, event.get("curve_error_bound_mm")


def selected_indices(xy, depth, cfg):
    result = [0, len(xy) - 1]
    arc = cumulative(xy)
    stack = [(0, len(xy) - 1)]
    while stack:
        first, last = stack.pop()
        if last <= first + 1:
            continue
        lo, hi = xy[first], xy[last]
        interior = slice(first + 1, last)
        fraction = (arc[interior] - arc[first]) / max(arc[last] - arc[first], 1e-12)
        p_error = np.abs(
            depth[interior] - np.interp(fraction, [0, 1], depth[[first, last]])
        )
        err = np.maximum(
            distance_to_segment(xy[interior], lo, hi) / cfg.chord_mm, p_error / 0.024
        )
        largest = int(np.argmax(err))
        if err[largest] > 1:
            split = first + 1 + largest
        elif arc[last] - arc[first] > cfg.max_segment_mm:
            split = int(
                np.clip(
                    np.searchsorted(arc, (arc[first] + arc[last]) * 0.5),
                    first + 1,
                    last - 1,
                )
            )
        else:
            continue
        result.append(split)
        stack.extend(((first, split), (split, last)))
    return sorted(result)


def pressure_depth(t, target, mode, cfg):
    if mode == "fixed":
        return np.zeros(len(t))
    if mode == "stroke":
        average = np.dot(np.diff(t), 0.5 * (target[1:] + target[:-1])) / (t[-1] - t[0])
        return np.full(len(t), cfg.depth(average))
    depths = cfg.depth(target)
    if mode == "response":
        filtered = np.zeros(len(t))
        for i, dt in enumerate(np.diff(t), 1):
            available = cfg.speed_mm_s[2] * 0.65 * dt
            diff = (depths[i] - filtered[i - 1]) * (-math.expm1(-dt / cfg.response_s))
            filtered[i] = filtered[i - 1] + np.clip(diff, -available, available)
        return filtered
    return depths


def frame_sizes(track):
    scale = track["page_mm_per_unit"]
    frame = np.asarray(track["frame_units"], float)
    if (
        type(scale) not in (float, int)
        or not 0.001 <= scale <= 10
        or frame.shape != (2, 2)
        or not np.isfinite(frame).all()
        or np.any(np.abs(frame * scale) > 2000)
    ):
        raise ValueError("Motion JSONの用紙枠またはmm換算が不正です。")
    size = (frame[1] - frame[0]) * scale
    if np.any(size <= 0) or np.any(size > 800):
        raise ValueError("用紙枠は最大800 mmの正の寸法が必要です。")
    return frame[0] * scale, size


def compile_motion(track, cfg, mode="response", check=lambda: None):
    if mode not in MODES:
        raise ValueError("筆圧モードを選択してください。")
    if cfg.holder == "fixed" and mode != "fixed":
        raise ValueError("固定式プロファイルでは一定接触モードを使用してください。")
    origin, paper = frame_sizes(track)
    # Extra rounding precision preserves the phase transitions at near-contact Z.
    paper = np.round(paper, 5)
    offset = np.asarray(cfg.tip_offset_mm)
    current = np.asarray(cfg.start_xyz_mm, dtype=float)
    plane, _ = cfg.plane()
    blocks, errors, ideal, bounds = [], [], [], []
    sample_count = 0

    def emit(end, feed, kind, stroke, p=0.0):
        nonlocal current
        end = np.round(end, 5)
        delta = end - current
        length = np.linalg.norm(delta)
        if length < 1e-9:
            return
        unit = delta / length
        f = (
            min(feed, axis_limit(unit, np.asarray(cfg.speed_mm_s)))
            if kind != "draw"
            else min(
                feed / max(float(np.linalg.norm(unit[:2])), 1e-12),
                axis_limit(unit, np.asarray(cfg.speed_mm_s)),
            )
        )
        # Quantize down at 0.5 mm/s except for very low axis-limited feeds.
        f = math.floor(f * (2 if f >= 1 else 60)) / (2 if f >= 1 else 60)
        blocks.append(Block(tuple(end), f, kind, stroke, float(p)))
        current = end

    for i, (t, source, target, source_bound) in enumerate(contacts(track), 1):
        check()
        xy = cfg.page_to_tip(source - origin)
        z = xy @ plane[:2] + plane[2]
        depth = pressure_depth(t, target, mode, cfg)
        keep = selected_indices(xy, depth, cfg)
        points = np.c_[xy, z - depth] - offset
        sample_count += len(t)
        if len(blocks) > 150_000:
            raise ValueError("線分数が上限を超えています。ページを分けてください。")
        top = points[0].copy()
        # Use a horizontal or ascending safety move before the approach as needed.
        current_tip = current + offset
        here_height = float(
            current_tip[:2] @ plane[:2] + plane[2] + cfg.lift_mm - offset[2]
        )
        next_height = float(z[0] + cfg.lift_mm - offset[2])
        shared = max(current[2], here_height, next_height)
        emit(np.r_[current[:2], shared], cfg.air_mm_s, "air", 0)
        emit(np.r_[top[:2], shared], cfg.air_mm_s, "air", 0)
        emit(np.r_[top[:2], next_height], cfg.air_mm_s, "air", 0)
        emit(top, 2.4, "lower", i, target[0])
        emitted = False
        for a, b in itertools.pairwise(keep):
            desired = max(float(np.linalg.norm(xy[b] - xy[a]) / (t[b] - t[a])), 0.30)
            p = float(target[b])
            before = len(blocks)
            emit(points[b], min(desired, cfg.draw_mm_s), "draw", i, p)
            emitted |= len(blocks) > before
            errors.extend(
                distance_to_segment(
                    xy[a : b + 1],
                    np.round(points[a, :2], 5) + offset[:2],
                    np.round(points[b, :2], 5) + offset[:2],
                ).tolist()
            )
        if not emitted:
            dwell = max(1, min(2000, round((t[-1] - t[0]) * 1000))) / 1000
            blocks.append(
                Block(tuple(current), 0, "draw", i, float(np.max(target)), dwell)
            )
        emit(np.r_[current[:2], z[-1] + cfg.lift_mm - offset[2]], 2.4, "lift", i)
        ideal.append(np.c_[t, xy, target].round(5).tolist())
        if (
            source_bound is not None
            and isinstance(source_bound, (float, int))
            and math.isfinite(source_bound)
        ):
            bounds.append(float(source_bound))
    if not ideal:
        raise ValueError("このページに筆記できる軌跡がありません。")
    rows = [
        HEADER,
        f"; PROFILE {profile_sha(cfg)}",
        f"; PAPER {paper[0]:.5f} {paper[1]:.5f}",
        ";SIM G21",
        ";SIM G90",
    ]
    for block in blocks:
        meta = f"{block.mode} {block.stroke} {block.target_pressure:.5f}"
        if block.dwell:
            rows.append(f";SIM G4 P{round(block.dwell * 1000)} | {meta}")
        else:
            x, y, z = block.end
            rows.append(
                f";SIM G1 X{x:.5f} Y{y:.5f} Z{z:.5f} F{math.floor(block.feed * 60 + 1e-8)} | {meta}"
            )
    return "\n".join(rows) + "\n", {
        "ideal": ideal,
        "ideal_seconds": track["events"][-1]["samples"]["t_s"][-1],
        "max_xy_error_mm": max(errors, default=0.0),
        "max_input_curve_bound_mm": max(bounds, default=None),
        "input_contact_samples": sample_count,
        "draw_moves": sum(b.mode == "draw" for b in blocks),
        "contacts": len(ideal),
    }
