"""Generate contact and flight from the same movement goals."""

import json
from dataclasses import dataclass
from hashlib import sha256
from math import ceil

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..phase14.geometry import curvature, stations, unit
from ..phase14.motion import motion_time, smoothstep, speed_envelope
from ..phase40.motion import Settings as LegacySettings
from ..phase40.motion import centerline_digest, contacts, event
from .plan import ACTIONS, C, D, H, L, R, S, fallback_kind


@dataclass(frozen=True)
class Settings(LegacySettings):
    lift_gain: float = 1.0


def lift_boundary(goal, length, gain, settings):
    action = ACTIONS[goal]
    return min(
        settings.draw_speed_mm_s
        * action.exit_fraction
        * np.sqrt(gain * settings.lift_gain),
        0.48 * np.sqrt(settings.tangent_accel_mm_s2 * length),
    )


def contact(
    curves,
    goal,
    clock,
    settings,
    refs,
    previous_gap,
    following_gap,
    observed,
    light_spans,
    policy=None,
    context=None,
    audit=False,
):
    profile = goal
    stages = {}
    gain = {L: settings.sweep_gain, R: settings.sweep_gain, H: settings.hook_gain}.get(
        goal, settings.stop_gain
    )
    action = ACTIONS[goal]
    if np.ptp(curves.reshape(-1, 2), axis=0).max() <= 1e-7:
        t = np.linspace(0, 0.072, 12)
        xy = np.repeat(curves[:1, 0], len(t), axis=0)
        k = np.zeros_like(t)
        velocity = np.zeros_like(xy)
        tangent = np.tile([1.0, 0.0], (len(t), 1))
        q = t / t[-1]
        error, length = 0.0, 0.0
    else:
        xy, s, error = stations(
            curves, settings.station_mm, settings.chord_tolerance_mm
        )
        length = float(s[-1])
        q = s / length
        raw, turn = curvature(xy, s)
        k = gaussian_filter1d(raw, 1.0)
        bend = np.clip(gaussian_filter1d(abs(turn), 1.1) / 0.60, 0, 1)
        tangent = unit(np.gradient(xy, axis=0))
        tangent[0] = (
            unit(curves[0, 1] - curves[0, 0])
            if np.linalg.norm(curves[0, 1] - curves[0, 0]) > 1e-8
            else tangent[0]
        )
        tangent[-1] = (
            unit(curves[-1, -1] - curves[-1, -2])
            if np.linalg.norm(curves[-1, -1] - curves[-1, -2]) > 1e-8
            else tangent[-1]
        )
        prior = min(previous_gap, 8.0) / 8
        following = min(following_gap, 8.0) / 8
        if policy is not None:
            speed, profile, stages = policy.pace(
                s, k, turn, tangent, goal, settings, context, observed
            )
        else:
            base = settings.draw_speed_mm_s * (
                0.37 + 0.63 * (1 - np.exp(-length / 3.0))
            )
            base *= 0.85 if goal in {D, C} else 1.0
            u = 0.27 + 0.73 * np.power(np.maximum(0, 4 * q * (1 - q)), 0.64)
            if goal in {L, R, H}:
                launch = smoothstep((q - (0.58 if goal in {L, R} else 0.72)) / 0.23)
                u += (0.45 if goal in {L, R} else 0.20) * launch * gain
            if goal == H:
                u *= 1 - 0.36 * np.exp(-(((q - 0.76) / 0.085) ** 2))
            if goal == S:
                u /= 1 + 0.45 * gain * smoothstep((q - 0.63) / 0.37)
            if observed is not None:
                real_drive = np.interp(q, observed["progress"], observed["speed"])
                u *= 0.72 + 0.28 * np.clip(real_drive, 0.34, 1.75)
            requested = base * u
            cap = requested * (1 - 0.30 * bend) / np.power(1 + (1.45 * k) ** 2, 0.15)
            curved = cap
            cap = np.minimum(
                cap, np.sqrt(settings.normal_accel_mm_s2 / np.maximum(abs(k), 1e-8))
            )
            start = 0 if goal == D else base * (0.13 + 0.08 * prior)
            end = lift_boundary(goal, length, gain, settings) * (
                0.88 + 0.12 * following
            )
            speed = speed_envelope(
                s, np.maximum(1, cap), settings.tangent_accel_mm_s2, start, end
            )
            if audit:
                stages = {
                    "requested_speed_mm_s": requested,
                    "curvature_shaped_speed_mm_s": curved,
                    "capped_speed_mm_s": cap,
                    "requested_entry_speed_mm_s": float(start),
                    "requested_exit_speed_mm_s": float(end),
                }
        velocity = tangent * speed[:, None]
        t = np.r_[
            0, np.cumsum(2 * np.diff(s) / np.maximum(1e-8, speed[:-1] + speed[1:]))
        ]
    v = np.linalg.norm(velocity, axis=1)
    curve_load = 0.11 * np.tanh(abs(k) * 0.85)
    hold = 0.56 + curve_load - 0.12 * np.tanh(v / settings.draw_speed_mm_s)
    release = np.clip(
        action.release - 0.037 * (gain - 1) - 0.030 * (settings.lift_gain - 1),
        0.48,
        0.94,
    )
    if goal == H:
        hold += 0.10 * np.exp(-(((q - 0.73) / 0.12) ** 2))
    if observed is not None:
        prior_load = np.interp(q, observed["progress"], observed["pressure_delta"])
        hold += np.clip(0.55 * prior_load, -0.13, 0.13)
    for start, end in light_spans:
        shoulder = max(0.012, (end - start) * 0.18)
        light = smoothstep((q - start) / shoulder) * smoothstep((end - q) / shoulder)
        hold *= 1 - 0.43 * light
    # The contact controller increases load after impact, then unloads according
    # to the movement goal. Stationary marks retain a distinct down/up dwell.
    rise = smoothstep(t / (0.027 if goal == D else 0.019))
    fall = 1 - smoothstep((q - release) / (1 - release))
    if goal in {L, R, C}:
        # Keep a narrow rolling contact close to the end of a moving release.
        fall **= 0.78
    pressure = np.clip(hold * rise * fall * settings.pressure_gain, 0, 0.94)
    pressure[[0, -1]] = 0
    accel = np.gradient(velocity, t, axis=0, edge_order=2)
    if policy is not None:
        pressure = policy.pressure(
            pressure, q, t, k, velocity, accel, goal, settings, context, observed
        )
        pressure[[0, -1]] = 0
    exported = event(
        t,
        xy,
        velocity,
        accel,
        pressure,
        k,
        tangent,
        True,
        clock,
        refs=refs,
        ending={L: "sweep", R: "sweep", C: "sweep"}.get(goal, goal),
        movement_goal=goal,
        length_mm=round(length, 7),
        curve_error_bound_mm=round(error, 7),
        light_contact=bool(light_spans),
    )
    exported["samples"]["height_rel"] = (-0.15 * pressure).round(7).tolist()
    if policy is not None or audit:
        exported["movement_profile"] = profile
        exported["samples"]["arc_progress"] = q.round(7).tolist()
        exported["samples"]["jerk_mm_s3"] = (
            np.gradient(accel, t, axis=0, edge_order=2).round(5).tolist()
        )
        for key, value in stages.items():
            if isinstance(value, np.ndarray):
                exported["samples"][key] = value.round(7).tolist()
            else:
                exported[key] = value
    return exported


def flight(
    start,
    end,
    v0,
    v1,
    clock,
    params,
    lead=None,
    trail=None,
    *,
    acceleration=None,
    prepare=0.0,
):
    distance = np.linalg.norm(end - start)
    duration = motion_time(
        float(distance), params.air_speed_mm_s, params.tangent_accel_mm_s2, 0.045
    )
    duration += prepare
    n = max(9, ceil(duration / 0.008) + 1)
    q = np.linspace(0, 1, n)
    delta = end - start
    # Quintic Hermite with position, velocity and acceleration at the ends.
    initial_a, final_a = (
        acceleration if acceleration is not None else (np.zeros(2), np.zeros(2))
    )
    c1 = v0 * duration
    c2 = 0.5 * initial_a * duration**2
    target = v1 * duration
    final = 0.5 * final_a * duration**2
    c3 = 10 * delta - 6 * c1 - 4 * target - 6 * c2 + final
    c4 = -15 * delta + 8 * c1 + 7 * target + 8 * c2 - 2 * final
    c5 = 6 * delta - 3 * c1 - 3 * target - 3 * c2 + final
    u = q[:, None]
    xy = start + c1 * u + c2 * u**2 + c3 * u**3 + c4 * u**4 + c5 * u**5
    v = (c1 + 2 * c2 * u + 3 * c3 * u**2 + 4 * c4 * u**3 + 5 * c5 * u**4) / duration
    a = (2 * c2 + 6 * c3 * u + 12 * c4 * u**2 + 20 * c5 * u**3) / duration**2
    if acceleration is not None:
        a[0], a[-1] = initial_a, final_a
    xy[0], xy[-1] = start, end
    v[0], v[-1] = v0, v1
    z = (
        min(1.15, 0.32 + 0.095 * distance)
        * params.lift_gain
        * (4 * q * (1 - q)) ** 1.15
    )
    row = event(
        q * duration,
        xy,
        v,
        a,
        np.zeros(n),
        np.zeros(n),
        unit(v),
        False,
        clock,
        leaves=lead,
        approaches=trail,
    )
    row["samples"]["height_rel"] = z.round(7).tolist()
    return row


def motion(
    document,
    settings=Settings(),
    *,
    observed=None,
    check=None,
    policy=None,
    audit=False,
):
    ordered = []
    for refs in contacts(document):
        if check is not None:
            check()
        strokes = [document["glyphs"][i]["strokes"][j] for i, j in refs]
        curves = np.concatenate(
            [
                np.asarray(s["cubics"], dtype=float) * settings.mm_per_unit
                for s in strokes
            ]
        )
        if not np.isfinite(curves).all() or not np.allclose(
            curves[1:, 0], curves[:-1, -1], rtol=0, atol=1e-7
        ):
            raise ValueError("Invalid or discontinuous movement geometry")
        goal = strokes[-1].get("movement", {}).get("goal") or fallback_kind(
            curves, settings.mm_per_unit * 100
        )
        light_spans = ()
        if any(stroke.get("inter_glyph", False) for stroke in strokes):
            sizes = [
                np.linalg.norm(np.diff(np.asarray(s["cubics"]), axis=1), axis=-1).sum()
                for s in strokes
            ]
            edges = np.r_[0, np.cumsum(sizes)] / max(sum(sizes), 1e-9)
            light_spans = tuple(
                (edges[i], edges[i + 1])
                for i, stroke in enumerate(strokes)
                if stroke.get("inter_glyph", False)
            )
        ordered.append((refs, curves, goal, light_spans))
    rows = []
    if policy is not None and policy.predictor is not None:
        lengths = [
            np.linalg.norm(np.diff(c, axis=1), axis=-1).sum() for _, c, _, _ in ordered
        ]
        median_length = max(float(np.median(lengths)), 0.001)
    else:
        median_length = 1.0
    clock = 0.0
    previous = None
    for index, (refs, curves, goal, light_spans) in enumerate(ordered):
        if check is not None:
            check()
        start, end = curves[0, 0], curves[-1, -1]
        prev_end = ordered[index - 1][1][-1, -1] if index else start
        next_start = ordered[index + 1][1][0, 0] if index + 1 < len(ordered) else end
        gap, next_gap = (
            np.linalg.norm(start - prev_end),
            np.linalg.norm(end - next_start),
        )
        owner = document["glyphs"][refs[0][0]]
        previous_index = ordered[index - 1][0][-1][0] if index else refs[0][0]
        crossed = previous_index != refs[0][0]
        previous_char = document["glyphs"][previous_index].get("character", "")
        context = {
            "refs": tuple(map(tuple, refs)),
            "pace": owner.get("pace_factor", 1.0),
            "incoming": start - prev_end if index else None,
            "outgoing": next_start - end if index + 1 < len(ordered) else None,
            "following_gap": float(next_gap),
            "pause": (0.10 if previous_char in {"。", "！", "？"} else 0.055)
            if crossed
            and (owner.get("phrase_start") or previous_char in {"、", "。", "！", "？"})
            else 0.0,
        }
        local_observed = (
            policy.predictor(curves, median_length)
            if policy is not None and policy.predictor
            else observed
        )
        stroke = contact(
            curves,
            goal,
            0.0,
            settings,
            refs,
            gap,
            next_gap,
            local_observed,
            light_spans,
            policy=policy,
            context=context,
            audit=audit,
        )
        state = stroke["samples"]
        entry = np.asarray(state["velocity_mm_s"][0])
        if previous is None:
            air_start = start - entry * 0.022
            old_v = np.zeros(2)
        else:
            air_start = np.asarray(previous["samples"]["xy_mm"][-1])
            old_v = np.asarray(previous["samples"]["velocity_mm_s"][-1])
        lead = previous["refs"] if previous else None
        if policy is not None:
            a0 = (
                np.asarray(previous["samples"]["accel_mm_s2"][-1])
                if previous
                else np.zeros(2)
            )
            air = policy.transition(
                air_start,
                start,
                old_v,
                entry,
                a0,
                np.asarray(state["accel_mm_s2"][0]),
                clock,
                settings,
                lead,
                refs,
                context,
            )
        else:
            air = flight(
                air_start, start, old_v, entry, clock, settings, lead=lead, trail=refs
            )
        rows.append(air)
        clock = air["samples"]["t_s"][-1]
        state["t_s"] = (np.asarray(state["t_s"]) + clock).round(7).tolist()
        rows.append(stroke)
        clock = state["t_s"][-1]
        previous = stroke
    speed = np.asarray(previous["samples"]["velocity_mm_s"][-1])
    end = np.asarray(previous["samples"]["xy_mm"][-1])
    if policy is None:
        departing = flight(
            end,
            end + speed * 0.025,
            speed,
            np.zeros(2),
            clock,
            settings,
            lead=previous["refs"],
        )
    else:
        departing = policy.transition(
            end,
            end + speed * 0.025,
            speed,
            np.zeros(2),
            np.asarray(previous["samples"]["accel_mm_s2"][-1]),
            np.zeros(2),
            clock,
            settings,
            previous["refs"],
            None,
            {},
        )
    rows.append(departing)
    result = {
        "schema": "potter-writing-motion/1",
        "model": "phase8.0" if policy is None else policy.model,
        "text": document.get("text", ""),
        "style": document.get("style"),
        "direction": document.get("direction", "horizontal"),
        "centerline_sha256": centerline_digest(document),
        "page_mm_per_unit": settings.mm_per_unit,
        "frame_units": document["frame_units"],
        "origin": "input page; x right, y down",
        "contact_semantics": "adjacent events share time, XY and XY velocity; endpoints have zero load",
        "height_semantics": "dimensionless simulation only; never a machine Z coordinate",
        "provenance": {
            "xy": "generated movement geometry or retained stroke anchor, then resampled",
            "time_and_kinematics": "generated drive and minimum-jerk flights with boundary velocities",
            "pressure": "generated relative load"
            if observed is None
            else "generated load with relative S-Pen profile",
            "pen_orientation": "generated shaft inclination and azimuth",
            "uncertainty": "writer force, absolute speed and contact height have no measurement calibration",
        },
        "events": rows,
    }
    if policy is not None:
        result["provenance"]["time_and_kinematics"] = (
            "role and time-domain pulses, geometric limits and boundary-state flight"
        )
        if policy.predictor is not None:
            result["provenance"]["pressure"] = (
                "relative load with conditional S-Pen prior"
            )
    result["motion_sha256"] = sha256(
        json.dumps(
            result, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    return result
