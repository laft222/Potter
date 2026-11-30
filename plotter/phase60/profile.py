"""Validate machine geometry and keep measured calibration separate from virtual values."""

import json
import math
import tomllib
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

SCHEMA = "potter-a1-profile/1"
DIALECT = "potter-a1-simulation/1"
MACHINE = "Bambu Lab A1 mini"


def finite(value, lo, hi, key):
    if (
        type(value) not in (float, int)
        or not math.isfinite(value)
        or not lo <= value <= hi
    ):
        raise ValueError(f"{key}: {lo}〜{hi} の有限な数値が必要です。")
    return float(value)


def vector(raw, count, lo, hi, key):
    if not isinstance(raw, (list, tuple)) or len(raw) != count:
        raise ValueError(f"{key}: {count} 個の値が必要です。")
    return tuple(finite(x, lo, hi, key) for x in raw)


@dataclass(frozen=True)
class Profile:
    schema: str
    name: str
    machine: str
    firmware: str
    dialect: str
    holder: str
    machine_min_mm: tuple
    machine_max_mm: tuple
    writing_min_mm: tuple
    writing_max_mm: tuple
    start_xyz_mm: tuple
    tip_offset_mm: tuple
    paper_origin_mm: tuple
    paper_angle_deg: float
    surface_z_mm: float
    lift_mm: float
    min_clearance_mm: float
    max_penetration_mm: float
    max_z_change_mm: float
    virtual_travel_mm: float
    response_s: float
    speed_mm_s: tuple
    accel_mm_s2: tuple
    draw_mm_s: float
    air_mm_s: float
    corner_mm: float
    chord_mm: float
    max_segment_mm: float
    surface_points: tuple
    force_table: tuple
    ink_table: tuple
    measurement: str = ""

    def data(self):
        return asdict(self)

    def plane(self):
        return self.height_fit

    @cached_property
    def height_fit(self):
        if not self.surface_points:
            return np.array([0, 0, self.surface_z_mm]), None
        points = np.asarray(self.surface_points)
        design = np.c_[points[:, :2], np.ones(len(points))]
        fit, _, rank, _ = np.linalg.lstsq(design, points[:, 2], rcond=None)
        if rank < 3:
            raise ValueError("紙面の高さ補正には非共線の3点以上が必要です。")
        if np.linalg.norm(fit[:2]) > 0.08:
            raise ValueError("紙面の推定傾斜が大きすぎます。測定点を確認してください。")
        err = float(np.max(np.abs(design @ fit - points[:, 2])))
        if err > 0.15:
            raise ValueError("紙面平面の最大残差が0.15 mmを超えています。")
        return fit, err

    def surface(self, xy):
        plane, _ = self.plane()
        return np.asarray(xy) @ plane[:2] + plane[2]

    def page_to_tip(self, xy):
        # Page y points down. Rotation is counterclockwise in machine XY.
        rotation = math.radians(self.paper_angle_deg)
        c, s = math.cos(rotation), math.sin(rotation)
        return np.asarray(xy) @ np.array([[c, s], [s, -c]]) + self.paper_origin_mm

    def tip_to_page(self, xy):
        return (
            self.page_to_tip(np.asarray(xy) - self.paper_origin_mm)
            - self.paper_origin_mm
        )

    def depth(self, pressure):
        p = np.clip(pressure, 0, 1)
        if self.force_table:
            z, force = np.asarray(self.force_table).T
            return np.interp(p * force[-1], force, z)
        return p * self.virtual_travel_mm

    def inferred_pressure(self, depth):
        d = np.maximum(depth, 0)
        if self.force_table:
            z, force = np.asarray(self.force_table).T
            return np.interp(d, z, force) / force[-1]
        return np.clip(d / max(1e-8, self.virtual_travel_mm), 0, 1)

    def release_blockers(self):
        problems = []
        if not self.measurement or len(self.surface_points) < 3:
            problems.append("紙面・取付機構の実測校正が未登録です。")
        if self.holder != "fixed" and not self.force_table:
            problems.append("Z変位と荷重の実測対応が未登録です。")
        if not self.firmware:
            problems.append("ファームウェア版が未登録です。")
        # Firmware/start-state checks require a separate qualification path.
        problems.append(
            "Phase 6.0には実機で適格性を確認したファームウェアと開始・復帰手順がありません。"
        )
        return problems


VECTORS = {
    "machine_min_mm": (3, 0, 180),
    "machine_max_mm": (3, 0, 180),
    "writing_min_mm": (2, 0, 180),
    "writing_max_mm": (2, 0, 180),
    "start_xyz_mm": (3, 0, 180),
    "tip_offset_mm": (3, -90, 90),
    "paper_origin_mm": (2, -300, 300),
    "speed_mm_s": (3, 0.3, 500),
    "accel_mm_s2": (3, 1, 10000),
}
SCALARS = {
    "paper_angle_deg": (-180, 180),
    "surface_z_mm": (0, 180),
    "lift_mm": (0.05, 10),
    "min_clearance_mm": (0.05, 10),
    "max_penetration_mm": (0, 5),
    "max_z_change_mm": (0.05, 15),
    "virtual_travel_mm": (0, 5),
    "response_s": (0.001, 2),
    "draw_mm_s": (0.3, 150),
    "air_mm_s": (0.3, 250),
    "corner_mm": (0.001, 0.2),
    "chord_mm": (0.005, 0.20),
    "max_segment_mm": (0.2, 5),
}


def table(raw, bounds, key):
    if not isinstance(raw, (tuple, list)) or len(raw) > 128:
        raise ValueError(f"{key}: 最大128行の配列が必要です。")
    return tuple(
        tuple(
            finite(value, *limit, key) for value, limit in zip(row, bounds, strict=True)
        )
        for row in raw
    )


def profile(raw):
    if not isinstance(raw, dict):
        raise TypeError("機器プロファイルはオブジェクトで指定してください。")
    allowed = Profile.__dataclass_fields__
    if set(raw) - allowed.keys():
        raise ValueError("機器プロファイルに未対応の設定があります。")
    fields = raw.copy()
    for key in ("name", "firmware", "measurement"):
        value = fields.get(key, "")
        if (
            not isinstance(value, str)
            or len(value) > 160
            or any(ord(c) < 32 for c in value)
        ):
            raise ValueError(f"{key}: 160文字以内の文字列が必要です。")
        fields[key] = value.strip()
    if (fields.get("schema"), fields.get("dialect"), fields.get("machine")) != (
        SCHEMA,
        DIALECT,
        MACHINE,
    ):
        raise ValueError("A1 miniのPhase 6.0プロファイルではありません。")
    if fields.get("holder") not in ("fixed", "spring", "sensor"):
        raise ValueError(
            "ペンホルダーは固定式・バネ式・センサー付きから選択してください。"
        )
    for key, limits in VECTORS.items():
        fields[key] = vector(fields[key], *limits, key)
    for key, limits in SCALARS.items():
        fields[key] = finite(fields[key], *limits, key)
    fields["surface_points"] = table(
        fields["surface_points"], [(0, 180)] * 3, "surface_points"
    )
    fields["force_table"] = table(
        fields["force_table"], [(0, 5), (0, 50)], "force_table"
    )
    fields["ink_table"] = table(
        fields["ink_table"], [(0.3, 150), (0, 10), (0, 1)], "ink_table"
    )
    cfg = Profile(**fields)
    for lo, hi in (
        (cfg.machine_min_mm, cfg.machine_max_mm),
        (cfg.writing_min_mm, cfg.writing_max_mm),
    ):
        if any(a >= b for a, b in zip(lo, hi, strict=True)):
            raise ValueError("可動範囲の下限は上限より小さくしてください。")
    if (
        not cfg.min_clearance_mm + 0.03 <= cfg.lift_mm
        or cfg.lift_mm + cfg.max_penetration_mm > cfg.max_z_change_mm
    ):
        raise ValueError("離筆高さ・最低離筆量・最大Z変位を確認してください。")
    if cfg.virtual_travel_mm > cfg.max_penetration_mm:
        raise ValueError("仮想押し込み量は許容Z軸変位以内にしてください。")
    if cfg.force_table:
        force = np.asarray(cfg.force_table)
        if (
            len(force) < 2
            or np.any(force[0])
            or np.any(np.diff(force, axis=0) <= 0)
            or force[-1, 0] > cfg.max_penetration_mm
        ):
            raise ValueError(
                "荷重表は [0, 0] から始まる、変位と荷重が厳密に増加する実測値を指定してください。"
            )
    if (cfg.surface_points or cfg.force_table or cfg.ink_table) and not cfg.measurement:
        raise ValueError("測定データの出典・セットアップを記録してください。")
    cfg.plane()
    return cfg


def read_profile(path):
    path = Path(path)
    if path.suffix == ".toml":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        if "profile" in data:
            return profile(data["profile"])
        nested = path.parent / data["profile_path"]
        return profile(tomllib.loads(nested.read_text(encoding="utf-8"))["profile"])
    return profile(json.loads(path.read_text(encoding="utf-8")))


def default_profile():
    return read_profile(Path(__file__).with_name("a1-mini.toml"))


def alignment(origin, x_axis):
    start = np.asarray(vector(origin, 2, 0, 180, "用紙原点"))
    along = np.asarray(vector(x_axis, 2, 0, 180, "用紙X方向の基準点")) - start
    if np.linalg.norm(along) < 5:
        raise ValueError("用紙の2基準点は5 mm以上離してください。")
    return math.degrees(math.atan2(along[1], along[0]))


def tip_offset(nozzle, tip):
    """Return the measured vector from nozzle coordinates to the mounted tip."""
    a = np.asarray(vector(nozzle, 3, 0, 180, "ノズル"))
    b = np.asarray(vector(tip, 3, 0, 180, "ペン先"))
    return (b - a).tolist()
