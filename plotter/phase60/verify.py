"""Read actual bytes independently and default-deny unsupported instructions."""

import re

import numpy as np

from .kinematics import Block, replay
from .protocol import HEADER, profile_sha

NUMBER = r"-?[0-9]{1,4}(?:\.[0-9]{1,5})?"
META = r" \| (air|lower|draw|lift) ([0-9]{1,5}) (0\.[0-9]{5}|1\.00000)"
MOVE = re.compile(
    rf";SIM G1 X({NUMBER}) Y({NUMBER}) Z({NUMBER}) F([1-9][0-9]{{0,5}}){META}", re.ASCII
)
DWELL = re.compile(rf";SIM G4 P([1-9][0-9]{{0,3}}){META}", re.ASCII)
PAPER = re.compile(rf"; PAPER ({NUMBER}) ({NUMBER})", re.ASCII)
EPS = 0.00004


def validate(text, cfg, check=lambda: None):
    errors, warnings = [], []
    blockers = cfg.release_blockers()

    def error(code, line, message):
        if len(errors) < 80:
            errors.append({"code": code, "line": line, "message": message})

    rows = text.splitlines()
    if len(text) > 12_000_000 or len(rows) > 150_010:
        error("size", 0, "ファイルや命令数が上限を超えています。")
        rows = []
    if not rows or rows[0] != HEADER:
        error("header", 1, "シミュレーション専用のヘッダーがありません。")
    if len(rows) < 2 or rows[1] != f"; PROFILE {profile_sha(cfg)}":
        error("profile", 2, "G-codeと機器プロファイルが一致しません。")
    page_line = PAPER.fullmatch(rows[2]) if len(rows) > 2 else None
    paper = np.asarray(page_line.groups(), float) if page_line else np.zeros(2)
    if np.any(paper <= 0) or np.any(paper > 800):
        error("paper", 3, "用紙寸法が不正です。")
    if rows[3:5] != [";SIM G21", ";SIM G90"]:
        error("modal", 4, "冒頭に mm・絶対座標モードが必要です。")
    offset = np.asarray(cfg.tip_offset_mm)
    current = np.asarray(cfg.start_xyz_mm)
    machine_min = np.asarray(cfg.machine_min_mm)
    machine_max = np.asarray(cfg.machine_max_mm)
    write_min = np.asarray(cfg.writing_min_mm)
    write_max = np.asarray(cfg.writing_max_mm)
    speed = np.asarray(cfg.speed_mm_s)

    def inside(point, lower, upper):
        return bool(np.all((point >= lower - EPS) & (point <= upper + EPS)))

    def tip_covered(pt):
        return inside(pt[:2], write_min, write_max) and inside(
            cfg.tip_to_page(pt[:2]),
            np.zeros(2),
            paper,
        )

    start_tip = current + offset
    if not inside(current, machine_min, machine_max) or not inside(
        start_tip[:2], np.zeros(2), np.full(2, 180)
    ):
        error("start", 0, "想定開始位置が可動範囲外です。")
    if start_tip[2] - cfg.surface(start_tip[:2]) < cfg.min_clearance_mm - EPS:
        error("start", 0, "想定開始位置の離筆高さが不足しています。")
    if page_line:
        polygon = cfg.page_to_tip(
            np.array([[0, 0], [paper[0], 0], paper, [0, paper[1]]])
        )
        if any(not inside(p, np.zeros(2), np.full(2, 180)) for p in polygon):
            warnings.append(
                {
                    "code": "paper-overhang",
                    "message": "用紙外形が公称ベッド範囲を越えます。接触経路は別に検査します。",
                }
            )
    sequence, stage, drawn = 0, "clear", False
    blocks = []
    for i, row in enumerate(rows[5:], 6):
        if i % 250 == 0:
            check()
        move = MOVE.fullmatch(row)
        dwell = DWELL.fullmatch(row)
        elapsed = 0.0
        if move:
            x, y, z, f, mode, stroke, p = move.groups()
            end = np.array([float(x), float(y), float(z)])
            f = float(f) / 60
        elif dwell:
            milliseconds, mode, stroke, p = dwell.groups()
            elapsed = int(milliseconds) / 1000
            if not 0 < elapsed <= 2 or mode != "draw":
                error("dwell", i, "停止時間は接触中の2秒以内に限ります。")
            end, f = current.copy(), 0.0
        else:
            # Whitelist the protocol exactly. Active G/M commands, offsets,
            # extrusion words and hidden extra words all land here.
            error("command", i, "未許可の命令、座標語、またはプロトコル外の行です。")
            continue
        stroke, p = int(stroke), float(p)
        dx = end - current
        length = float(np.linalg.norm(dx))
        if not elapsed and length < 1e-9:
            error("zero-move", i, "移動命令に変位がありません。")
        if length > 0:
            commanded = np.abs(dx) / length * f
            if np.any(commanded > speed + 1e-5):
                error("axis-speed", i, "軸ごとの送り速度上限を超えています。")
            xy_speed = float(np.linalg.norm(commanded[:2]))
            if (
                mode == "draw"
                and xy_speed > cfg.draw_mm_s + 0.0001
                or mode == "air"
                and f > cfg.air_mm_s + 0.0001
            ):
                error("feed", i, "動作モードの送り速度上限を超えています。")
        a, b = current + offset, end + offset
        za, zb = (float(q[2] - cfg.surface(q[:2])) for q in (a, b))
        if not inside(end, machine_min, machine_max) or not inside(
            b[:2], np.zeros(2), np.full(2, 180)
        ):
            error("range", i, "ノズル座標またはペン先が可動範囲外です。")
        if mode == "air":
            if stage != "clear" or stroke != 0 or p:
                error(
                    "stroke-order",
                    i,
                    "接触中の空中移動または離筆メタデータが不正です。",
                )
            if min(za, zb) < cfg.min_clearance_mm - EPS:
                error("clearance", i, "空中移動の離筆量が不足しています。")
        elif mode == "lower":
            if stage != "clear" or stroke != sequence + 1:
                error("stroke-order", i, "筆画開始の状態または順序が不正です。")
            sequence, stage, drawn = stroke, "contact", False
            if (
                np.linalg.norm(dx[:2]) > EPS
                or abs(dx[2]) > cfg.max_z_change_mm + EPS
                or za < cfg.min_clearance_mm - EPS
                or zb > EPS
            ):
                error(
                    "approach",
                    i,
                    "接触動作は十分な高さから許容Z変位内で垂直に下ろしてください。",
                )
            if not tip_covered(b) or zb < -cfg.max_penetration_mm - EPS:
                error(
                    "contact", i, "接触位置が筆記範囲外か押し込み上限を超えています。"
                )
        elif mode == "draw":
            if stage != "contact" or stroke != sequence:
                error("stroke-order", i, "接触前または他の筆画の描画です。")
            drawn = True
            if not tip_covered(a) or not tip_covered(b):
                error(
                    "writing-range",
                    i,
                    "接触移動が用紙または筆記可能領域を越えています。",
                )
            if max(za, zb) > EPS or min(za, zb) < -cfg.max_penetration_mm - EPS:
                error("contact-z", i, "接触移動のZ座標が許容範囲外です。")
            if cfg.holder == "fixed" and min(za, zb) < -EPS:
                error("fixed-z", i, "固定式機構に押し込みが指定されています。")
        else:
            if stage != "contact" or not drawn or stroke != sequence or p:
                error("stroke-order", i, "描画がない筆画、または終了順序が不正です。")
            stage = "clear"
            if (
                np.linalg.norm(dx[:2]) > EPS
                or abs(dx[2]) > cfg.max_z_change_mm + EPS
                or za > EPS
                or zb < cfg.min_clearance_mm - EPS
            ):
                error("lift", i, "終了時にXYを止めたまま十分に離筆する必要があります。")
        blocks.append(Block(tuple(end), f, mode, stroke, p, elapsed))
        current = end
    if not sequence or stage != "clear" or not blocks or blocks[-1].mode != "lift":
        error("end", len(rows), "有効な筆画の最後は離筆で終える必要があります。")
    timeline = [] if errors else replay(blocks, cfg)
    for event in timeline:
        a = np.asarray(event["accel_axis_mm_s2"])
        if not np.isfinite(a).all() or np.any(a > np.asarray(cfg.accel_mm_s2) + 1e-4):
            error("acceleration", 0, "再解析した加速度が軸の制約を超えています。")
            break
    return {
        "simulation_ok": not errors,
        "release_allowed": False,
        "release_blockers": blockers,
        "warnings": warnings,
        "errors": errors,
        "timeline": timeline if not errors else [],
        "paper_mm": paper.tolist(),
        "last_xyz_mm": current.tolist(),
    }


def summarize(report, cfg):
    timeline = report["timeline"]
    distance = {"draw": 0.0, "air": 0.0, "lower": 0.0, "lift": 0.0}
    pressure_errors = []
    peak_z = 0.0
    depths = []
    for event in timeline:
        delta = np.subtract(event["to"], event["from"])
        length = float(np.linalg.norm(delta))
        mode = event["mode"]
        distance[mode] += length
        tip = np.asarray(event["to"]) + cfg.tip_offset_mm
        depth = float(cfg.surface(tip[:2]) - tip[2])
        event["relative_pressure_command"] = (
            round(float(cfg.inferred_pressure(depth)), 5)
            if mode in {"draw", "lower"}
            else 0.0
        )
        if mode == "draw":
            depths.append(depth)
            pressure_errors.append(
                abs(event["pressure_target"] - event["relative_pressure_command"])
            )
        if length > 0:
            peak_z = max(peak_z, event["peak_mm_s"] * abs(delta[2]) / length)
    return {
        "seconds": timeline[-1]["end_s"] if timeline else None,
        "distance_mm": {k: round(v, 4) for k, v in distance.items()},
        "blocks": len(timeline),
        "command_pressure_mae_at_blocks": float(np.mean(pressure_errors))
        if pressure_errors
        else None,
        "max_penetration_mm": max(depths, default=None),
        "peak_z_mm_s": peak_z,
        "peak_accel_axis_mm_s2": np.max(
            [e["accel_axis_mm_s2"] for e in timeline], axis=0
        ).tolist()
        if timeline
        else None,
    }
