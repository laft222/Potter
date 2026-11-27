"""Parameterize ordered centerlines in time without altering their shape."""

import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain
from math import ceil

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..phase14.geometry import curvature, infer_gesture, stations, unit
from ..phase14.motion import motion_time, pulse_velocity, smoothstep, speed_envelope


@dataclass(frozen=True)
class Settings:
    mm_per_unit: float = 0.1
    station_mm: float = 0.15
    chord_tolerance_mm: float = 0.025
    draw_speed_mm_s: float = 57.0
    air_speed_mm_s: float = 145.0
    tangent_accel_mm_s2: float = 1250.0
    normal_accel_mm_s2: float = 920.0
    pressure_response_s: float = 0.021
    pressure_gain: float = 1.0
    sweep_gain: float = 1.0
    stop_gain: float = 1.0
    hook_gain: float = 1.0

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError(
                "Motion scale, speeds and time constants must be finite and positive"
            )


def contacts(document):
    """Use authored contact groups when present, with a one-stroke legacy default."""
    ordered = [
        (i, j)
        for i, g in enumerate(document["glyphs"])
        for j in range(len(g["strokes"]))
    ]
    provided = document.get("pen_sequences")
    groups = (
        [list(map(tuple, g)) for g in provided]
        if provided is not None
        else [[a] for a in ordered]
    )
    if not groups or not all(groups) or list(chain.from_iterable(groups)) != ordered:
        raise ValueError(
            "Pen contact groups must cover all strokes in order exactly once"
        )
    return groups


def centerline_digest(document):
    pairs = [
        [document["glyphs"][i]["strokes"][j]["cubics"] for i, j in group]
        for group in contacts(document)
    ]
    return sha256(
        json.dumps(pairs, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def pace(progress, distance, k, corner, gesture, settings, cadence, neighbor):
    base = (
        settings.draw_speed_mm_s
        * cadence
        * (0.48 + 0.52 * (1 - np.exp(-distance[-1] / 2.5)))
    )
    demand = base * pulse_velocity(progress, gesture)
    demand *= (1 + (1.6 * np.abs(k)) ** 2) ** (-1 / 6)
    end = gesture.ending
    if end in {"sweep", "hook"}:
        demand += (
            base
            * (0.50 if end == "sweep" else 0.28)
            * (settings.sweep_gain if end == "sweep" else settings.hook_gain)
            * smoothstep((progress - 0.57) / 0.20)
        )
    if end == "stop" and settings.stop_gain != 1:
        demand *= 1 / (
            1 + (settings.stop_gain - 1) * 0.50 * smoothstep((progress - 0.68) / 0.26)
        )
    if end == "dot":
        demand *= 0.75
    demand *= 1 - 0.24 * np.clip(gaussian_filter1d(np.abs(corner), 1.30) / 0.65, 0, 1)
    demand *= 1 + 0.07 * (neighbor - 0.5) * (1 - progress)
    demand = np.minimum(
        demand, np.sqrt(settings.normal_accel_mm_s2 / np.maximum(np.abs(k), 1e-8))
    )
    speed = speed_envelope(
        distance, np.maximum(1.0, demand), settings.tangent_accel_mm_s2, 0, 0
    )
    elapsed = np.r_[
        0, np.cumsum(2 * np.diff(distance) / np.maximum(1e-6, speed[1:] + speed[:-1]))
    ]
    return speed, elapsed


def pressure_prior(q, k, velocity, ending, neighbor=0.5):
    build = 0.18 + 0.39 * smoothstep(q / 0.22)
    bend = 0.10 * np.tanh(np.abs(k) * 0.76)
    local = build + bend + 0.05 * np.exp(-(((q - 0.19) / 0.16) ** 2)) * neighbor
    # The last moving contact of a sweep unloads earlier than a stop.
    release_from = {"sweep": 0.62, "hook": 0.78, "stop": 0.91, "dot": 0.72}[ending]
    sustain = {"sweep": 0.12, "hook": 0.17, "stop": 0.40, "dot": 0.25}[ending]
    taper = smoothstep((q - release_from) / (1 - release_from))
    return (local + 0.044 * np.tanh((24 - velocity) / 25)) * (
        1 - taper
    ) + sustain * taper


def pressure_features(q, turn_strength, relative_speed):
    return np.column_stack(
        (
            np.ones(len(q)),
            smoothstep(q / 0.22),
            smoothstep((q - 0.72) / 0.28),
            q,
            np.tanh(turn_strength),
            np.tanh(np.log(np.maximum(relative_speed, 0.08))),
            np.tanh(np.log(np.maximum(relative_speed, 0.08))) * q,
        )
    )


def pressure_trace(prior, q, k, speed, t, light, settings, coefficients):
    goal = prior.copy()
    if coefficients is not None:
        median = max(1e-9, float(np.median(speed[1:-1])))
        relative = pressure_features(q, np.abs(k) * 0.7, speed / median) @ coefficients
        # Transfer only the within-stroke modulation of an uncalibrated stylus.
        relative -= np.median(relative)
        goal = goal + np.clip(relative * 0.31, -0.092, 0.092)
    goal *= 1 - 0.44 * light
    filtered = np.zeros_like(goal)
    for j, dt in enumerate(np.diff(t), 1):
        gain = -np.expm1(-dt / settings.pressure_response_s)
        filtered[j] = filtered[j - 1] + gain * (goal[j] - filtered[j - 1])
    envelope = smoothstep(t / 0.018) * smoothstep((t[-1] - t) / 0.020)
    return np.clip(filtered * envelope * settings.pressure_gain, 0, 0.95)


def angles(tangent, touching, k):
    theta = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    # Angle of the pen shaft from the surface normal, separately from heading.
    tilt = 35 + 5 * np.cos(theta - 0.70) + 1.5 * np.tanh(k)
    if not touching:
        tilt = np.full(len(theta), 35.0)
    return (
        np.degrees(theta),
        tilt,
        (43 + 10 * np.sin(theta - 0.45)) if touching else np.full(len(theta), 43.0),
    )


def event(
    t, xy, velocity, acceleration, pressure, k, tangent, touch, start, **metadata
):
    speed = np.linalg.norm(velocity, axis=1)
    heading, tilt, azimuth = angles(tangent, touch, k)
    columns = {
        "t_s": t + start,
        "xy_mm": xy,
        "pressure_rel": pressure,
        "velocity_mm_s": velocity,
        "speed_mm_s": speed,
        "accel_mm_s2": acceleration,
        "heading_deg": heading,
        "tilt_from_normal_deg": tilt,
        "azimuth_deg": azimuth,
        "curvature_mm_inv": k,
    }
    return {
        "state": "contact" if touch else "pen_up",
        "samples": {key: value.round(7).tolist() for key, value in columns.items()},
        **metadata,
    }


def flight(start, end, clock, settings):
    vector = end - start
    duration = motion_time(
        float(np.linalg.norm(vector)),
        settings.air_speed_mm_s,
        settings.tangent_accel_mm_s2,
        0.034,
    )
    q = np.linspace(0, 1, max(7, ceil(duration / 0.009) + 1))
    pos = q**3 * (10 - 15 * q + 6 * q * q)
    v = 30 * q**2 * (1 - q) ** 2 / duration
    a = 60 * q * (1 - q) * (1 - 2 * q) / duration**2
    tangents = np.tile(unit(vector), (len(q), 1))
    zero = np.zeros_like(q)
    return event(
        q * duration,
        start + pos[:, None] * vector,
        v[:, None] * vector,
        a[:, None] * vector,
        zero,
        zero,
        tangents,
        False,
        clock,
    )


def contact_event(
    curves,
    sub_lengths,
    light_parts,
    clock,
    settings,
    cadence,
    neighbor,
    coefficients,
    refs,
):
    if np.ptp(curves.reshape(-1, 2), axis=0).max() <= 1e-7:
        t = np.linspace(0, 0.104 / cadence, 13)
        p = np.clip(
            0.49
            * smoothstep(t / 0.041)
            * smoothstep((t[-1] - t) / 0.037)
            * settings.pressure_gain,
            0,
            0.95,
        )
        xy = np.repeat(curves[:1, 0], len(t), axis=0)
        zero = np.zeros_like(xy)
        direction = np.repeat([[1.0, 0.0]], len(t), axis=0)
        return event(
            t,
            xy,
            zero,
            zero,
            p,
            np.zeros(len(t)),
            direction,
            True,
            clock,
            refs=refs,
            ending="dot",
            orientation="stationary",
            curve_error_bound_mm=0.0,
            length_mm=0.0,
            light_contact=False,
        )
    xy, distance, error = stations(
        curves, settings.station_mm, settings.chord_tolerance_mm
    )
    q = distance / distance[-1]
    gesture = infer_gesture(curves, 100 * settings.mm_per_unit)
    k, turn = curvature(xy, distance)
    filtered = gaussian_filter1d(k, 1.15)
    speed, t = pace(q, distance, filtered, turn, gesture, settings, cadence, neighbor)
    tangent = unit(np.gradient(xy, axis=0))
    velocity = tangent * speed[:, None]
    acceleration = np.gradient(velocity, t, axis=0, edge_order=2)
    light = np.zeros(len(q))
    if any(light_parts):
        edges = np.r_[0, np.cumsum(sub_lengths)]
        edges /= edges[-1]
        for i, is_light in enumerate(light_parts):
            if is_light:
                start, end = edges[i : i + 2]
                varied = min(0.04, max(0.01, (end - start) * 0.25))
                light = np.maximum(
                    light,
                    smoothstep((q - start) / varied) * smoothstep((end - q) / varied),
                )
    pressure = pressure_trace(
        pressure_prior(q, filtered, speed, gesture.ending, neighbor),
        q,
        filtered,
        speed,
        t,
        light,
        settings,
        coefficients,
    )
    heading = xy[-1] - xy[0]
    orientation = (
        "horizontal"
        if abs(heading[0]) > 2.6 * abs(heading[1])
        else "vertical"
        if abs(heading[1]) > 2.6 * abs(heading[0])
        else "oblique"
    )
    return event(
        t,
        xy,
        velocity,
        acceleration,
        pressure,
        filtered,
        tangent,
        True,
        clock,
        refs=refs,
        ending=gesture.ending,
        orientation=orientation,
        curve_error_bound_mm=round(error, 7),
        length_mm=round(float(distance[-1]), 7),
        light_contact=bool(any(light_parts)),
    )


def motion(document, settings=Settings(), fit=None, *, check=None):
    from ..natural_hand.render import bounds

    coeff = (
        None if fit is None else np.asarray(fit["pressure_coefficients"], dtype=float)
    )
    events = []
    clock = 0.0
    previous = None
    cadence = {"quick": 1.24, "neat": 0.86}.get(document.get("style"), 1.0)
    for refs in contacts(document):
        if check is not None:
            check()
        strokes = [document["glyphs"][i]["strokes"][j] for i, j in refs]
        pieces = [
            np.asarray(s["cubics"], dtype=float) * settings.mm_per_unit for s in strokes
        ]
        curves = np.concatenate(pieces)
        if not np.isfinite(curves).all() or not np.allclose(
            curves[1:, 0], curves[:-1, -1], rtol=0, atol=1e-7
        ):
            raise ValueError(
                f"Discontinuous or non-finite centerline in contact group {refs}"
            )
        pos = curves[0, 0]
        gap = 0.0 if previous is None else float(np.linalg.norm(pos - previous))
        if previous is not None:
            move = flight(previous, pos, clock, settings)
            events.append(move)
            clock = move["samples"]["t_s"][-1]
        lengths = [
            float(np.linalg.norm(np.diff(p, axis=1), axis=2).sum()) for p in pieces
        ]
        item = contact_event(
            curves,
            lengths,
            [s.get("inter_glyph", False) for s in strokes],
            clock,
            settings,
            cadence,
            np.exp(-gap / 4.5),
            coeff,
            refs,
        )
        events.append(item)
        clock = item["samples"]["t_s"][-1]
        previous = curves[-1, -1]
    # Export an explicit final lift, with no inferred movement along the page.
    events.append(flight(previous, previous, clock, settings))
    result = {
        "schema": "potter-writing-motion/1",
        "centerline_sha256": centerline_digest(document),
        "text": document.get("text", ""),
        "style": document.get("style"),
        "direction": document.get("direction", "horizontal"),
        "page_mm_per_unit": settings.mm_per_unit,
        "frame_units": document["frame_units"]
        if "frame_units" in document
        else np.asarray(bounds(document)).tolist(),
        "origin": "input page; x right, y down",
        "contact_semantics": "adjacent events share the boundary time and position",
        "provenance": {
            "xy": "resampled input Bézier; millimetre scale is assumed",
            "time_and_kinematics": "generated scalar lognormal-inspired retiming and minimum-jerk flight",
            "pressure": "generated relative load with bounded S-Pen modulation"
            if fit
            else "generated relative load",
            "pen_orientation": "generated shaft inclination and azimuth; heading derived from the path",
            "uncertainty": "force in newtons, device calibration and human timing are not identified",
        },
        "events": events,
    }
    result["motion_sha256"] = sha256(
        json.dumps(
            result, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    return result
