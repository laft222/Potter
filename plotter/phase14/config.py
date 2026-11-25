"""Numeric, explicitly provisional parameters for Phase 1.4 simulations."""
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

from ..phase13.build import read_settings


@dataclass(frozen=True)
class Human:
    normal_speed_mm_s: float
    flourish_speed_mm_s: float
    fine_curve_speed_mm_s: float
    air_speed_mm_s: float
    tangent_acceleration_mm_s2: float
    contact_pause_s: float


@dataclass(frozen=True)
class Pen:
    ball_diameter_mm: float
    reference_force_n: float
    nominal_line_width_mm: float
    width_force_gain: float
    coefficient_of_friction: float
    ink_response_s: float


@dataclass(frozen=True)
class Machine:
    xy_draw_speed_mm_s: float
    xy_flourish_speed_mm_s: float
    xy_travel_speed_mm_s: float
    xy_acceleration_mm_s2: float
    z_speed_mm_s: float
    z_acceleration_mm_s2: float
    junction_delta_mm_s: float
    chord_tolerance_mm: float
    max_segment_mm: float
    min_segment_s: float
    lift_clearance_mm: float
    work_area_x_mm: float
    work_area_y_mm: float
    edge_reserve_mm: float
    z_force_tracking: float
    holder_stiffness_n_per_mm: float
    holder_damping_ratio: float
    holder_resonance_hz: float
    holder_lateral_compliance_mm_per_n: float
    z_backlash_mm: float
    holder_delay_s: float
    z_surface_offset_mm: float


@dataclass(frozen=True)
class Settings:
    source: object
    output: Path
    seed: int
    variant: int
    strength: float
    sizes: tuple
    default_size: float
    fps: int
    human: Human
    pen: Pen
    machine: Machine


def safe_output(path):
    path = path.resolve()
    protected = {"phase1", "phase1.1", "phase1.2", "phase1.3", "ballpoint", "smoke"}
    if any(p.parent.name == "runs" and p.name in protected for p in (path, *path.parents)):
        raise ValueError("Phase 1.4 needs a new output folder")
    return path


def load_settings(path, out=None):
    path = path.resolve()
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    run = cfg["experiment"]
    f = [Human(**cfg["human"]), Pen(**cfg["pen"]), Machine(**cfg["machine"])]
    may_be_zero = {"z_backlash_mm", "holder_delay_s", "contact_pause_s", "coefficient_of_friction",
                   "width_force_gain", "z_force_tracking", "edge_reserve_mm"}
    for parameters in f:
        for name, value in vars(parameters).items():
            if not math.isfinite(value) or (name != "z_surface_offset_mm" and
                    (value < 0 or (value == 0 and name not in may_be_zero))):
                raise ValueError(f"Invalid simulation setting {name}")
    if (run["seed"] < 0 or not 0 <= run["variant"] <= 16 or not 0 <= run["strength"] <= 2
            or not 12 <= run["animation_fps"] <= 60 or not run["letter_sizes_mm"]
            or not all(2.5 <= s <= 25 for s in run["letter_sizes_mm"])
            or run["default_size_mm"] not in run["letter_sizes_mm"]):
        raise ValueError("Invalid experiment sizes, animation frequency, seed or variant")
    machine = f[-1]
    if (max(machine.xy_draw_speed_mm_s, machine.xy_flourish_speed_mm_s, machine.xy_travel_speed_mm_s) > 500
            or machine.xy_acceleration_mm_s2 > 10000 or machine.holder_delay_s > .3
            or machine.holder_resonance_hz > 100 or machine.chord_tolerance_mm < .005
            or not 0 <= machine.z_force_tracking <= 1
            or min(machine.work_area_x_mm, machine.work_area_y_mm) <= 2*machine.edge_reserve_mm
            or max(machine.work_area_x_mm, machine.work_area_y_mm) > 180.
            or abs(machine.z_surface_offset_mm) >= machine.lift_clearance_mm):
        raise ValueError("Invalid machine limits or calibration parameters")
    return Settings(read_settings(path.parent / run["source"]),
                    safe_output(out or path.parent / run["output"]), run["seed"], run["variant"], run["strength"],
                    tuple(run["letter_sizes_mm"]), run["default_size_mm"], run["animation_fps"], *f)
