"""Role-dependent drives, pulse synthesis and contact/flight lookahead."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..phase14.geometry import unit
from ..phase14.motion import smoothstep, speed_envelope
from ..phase80.motion import flight
from ..phase80.plan import C, D, H, L, R, S

# Location (log-time mean), spread and contribution of each submovement.
PULSES = {
    S: ((-0.99, 0.43, 1.0), (-0.54, 0.24, 0.43)),
    L: ((-1.21, 0.40, 0.72), (-0.49, 0.28, 1.05)),
    R: ((-1.40, 0.42, 0.54), (-0.46, 0.26, 1.33)),
    H: ((-1.23, 0.42, 1.16), (-0.33, 0.175, 0.75)),
    C: ((-1.29, 0.43, 0.80), (-0.60, 0.30, 0.67)),
    D: ((-1.03, 0.36, 1.0),),
    "sweep-middle": ((-1.32, 0.42, 0.72), (-0.65, 0.28, 1.0)),
    "sweep-brake": ((-1.17, 0.39, 1.0), (-0.58, 0.30, 0.55)),
}
ROLE_SPEED = {
    S: (0.29, 0.92, 1.02, 1.0, 0.80, 0.15),
    L: (0.26, 0.75, 0.93, 0.91, 1.02, 0.72),
    R: (0.25, 0.65, 0.81, 0.97, 1.13, 0.88),
    H: (0.27, 0.84, 1.0, 0.76, 0.50, 0.66),
    C: (0.29, 0.75, 0.98, 0.87, 0.74, 0.52),
    D: (0.15, 0.74, 0.92, 0.73, 0.42, 0.18),
    "sweep-middle": (0.25, 0.74, 1.04, 1.0, 0.92, 0.57),
    "sweep-brake": (0.28, 0.86, 1.06, 0.92, 0.69, 0.35),
}
GRID = (0, 0.14, 0.36, 0.59, 0.80, 1.0)


@lru_cache(maxsize=8)
def pulse_curve(kind):
    """Superpose time-domain lognormal pulses and integrate to arc progress."""
    t = np.linspace(0.009, 1.17, 190)
    v = sum(
        gain * np.exp(-0.5 * ((np.log(t) - mu) / spread) ** 2) / (t * spread)
        for mu, spread, gain in PULSES[kind]
    )
    q = np.r_[0, np.cumsum((v[1:] + v[:-1]) * 0.5 * np.diff(t))]
    return q / q[-1], 0.20 + 0.90 * v / np.quantile(v, 0.9)


def alignment(tangent, target):
    if target is None or np.linalg.norm(target) < 1e-6:
        return 0.0
    return float(np.clip(tangent @ unit(target), -1.0, 1.0))


def signed_acceleration(v, a):
    return (unit(v) * a).sum(axis=1)


@dataclass
class Policy:
    profile: str = "pulse"
    anticipate: bool = True
    coordinated: bool = True
    wording: bool = True
    frozen: dict | None = None
    predictor: object = None
    constant_speed: dict | None = None
    model: str = "phase8.1"

    def pace(self, s, k, turn, tangent, goal, params, context, observed):
        q = s / s[-1]
        size = float(s[-1])
        rhythm = context["pace"] if self.wording else 1.0
        base = (
            params.draw_speed_mm_s * rhythm * (0.39 + 0.61 * (1 - np.exp(-size / 2.7)))
        )
        aim = alignment(tangent[-1], context["outgoing"]) if self.anticipate else 0.0
        lead = alignment(tangent[0], context["incoming"]) if self.anticipate else 0.0
        kind = goal
        if goal in {L, R}:
            if aim < -0.42 and context["following_gap"] < 7:
                kind = "sweep-brake"
            elif size < 4.3 or abs(k[-4:]).max() > 1.4:
                kind = "sweep-middle"
        if self.profile == "constant":
            value = (
                self.constant_speed.get(context["refs"], base)
                if self.constant_speed
                else base
            )
            v = np.full_like(q, value)
            return (
                v,
                kind,
                {
                    "requested_speed_mm_s": v,
                    "curvature_shaped_speed_mm_s": v,
                    "capped_speed_mm_s": v,
                    "requested_exit_speed_mm_s": float(value),
                },
            )
        if self.profile == "role":
            demand = np.interp(q, GRID, ROLE_SPEED[kind])
        else:
            prog, amp = pulse_curve(kind)
            demand = np.interp(q, prog, amp)
        if kind in {L, R}:
            demand += (0.42 if kind == R else 0.31) * smoothstep((q - 0.55) / 0.45)
        if kind == H:
            demand *= 1 - 0.48 * np.exp(-(((q - 0.76) / 0.093) ** 2))
            demand += 0.30 * smoothstep((q - 0.81) / 0.19)
        if kind == S:
            demand *= 1 - 0.72 * smoothstep((q - 0.73) / 0.27)
        if observed is not None:
            learned = np.interp(q, observed["progress"], observed["speed"])
            demand *= 0.68 + 0.32 * np.clip(learned, 0.29, 1.6)
        wanted = demand * base
        exit_factor = {
            R: 0.80,
            L: 0.70,
            H: 0.48,
            C: 0.28,
            S: 0.0,
            D: 0.14,
            "sweep-middle": 0.61,
            "sweep-brake": 0.37,
        }[kind]
        gain = {
            R: params.sweep_gain,
            L: params.sweep_gain,
            H: params.hook_gain,
            S: params.stop_gain,
        }.get(goal, 1.0)
        if goal == S:
            wanted /= 1 + 0.45 * (gain - 1) * smoothstep((q - 0.65) / 0.35)
        exit_goal = min(
            base * exit_factor * np.sqrt(gain * params.lift_gain) * (0.94 + 0.18 * aim),
            0.62 * np.sqrt(size * params.tangent_accel_mm_s2),
        )
        if goal in {L, R, H, C}:
            wanted += np.maximum(0, exit_goal - wanted[-1]) * smoothstep(
                (q - 0.86) / 0.14
            )
        look = max(1, int(np.ceil(0.37 / max(0.05, np.median(np.diff(s))))))
        # Curvature ahead slows the pen before it reaches the corner.
        ahead = maximum_filter1d(np.abs(k), 2 * look + 1, mode="nearest", origin=-look)
        bend = maximum_filter1d(abs(turn), 2 * look + 1, mode="nearest", origin=-look)
        shape = wanted / np.power(1 + (0.88 * ahead) ** 2, 1 / 6)
        shape *= 1 - 0.26 * np.tanh(bend / 0.52)
        capped = np.minimum(
            shape, np.sqrt(params.normal_accel_mm_s2 / np.maximum(abs(k), 1e-8))
        )
        entry_goal = base * (0.16 + 0.045 * lead) if goal != D else 0.0
        speed = speed_envelope(
            s, capped, params.tangent_accel_mm_s2, entry_goal, exit_goal
        )
        return (
            speed,
            kind,
            {
                "requested_speed_mm_s": wanted,
                "curvature_shaped_speed_mm_s": shape,
                "capped_speed_mm_s": capped,
                "requested_entry_speed_mm_s": float(entry_goal),
                "requested_exit_speed_mm_s": float(exit_goal),
            },
        )

    def pressure(self, p, q, t, k, v, accel, goal, params, context, observed):
        if self.frozen is not None:
            source = self.frozen.get(context["refs"])
            if source is not None:
                return np.interp(q, source[0], source[1])
        if not self.coordinated:
            return p
        tangential = signed_acceleration(v, accel)
        load = np.tanh(tangential / 760)
        released = (
            smoothstep((q - 0.51) / 0.35)
            if goal in {L, R, H, C}
            else smoothstep((q - 0.78) / 0.20)
        )
        fast = np.tanh(np.linalg.norm(v, axis=1) / max(9.0, params.draw_speed_mm_s))
        # Separate early propulsion from late unloading and tight turns.
        factor = (
            1
            + 0.082 * load * (1 - 2 * released)
            + 0.07 * np.tanh(abs(k) * 0.7)
            - 0.085 * fast
        )
        if observed is not None:
            factor += np.clip(
                np.interp(q, observed["progress"], observed["pressure_delta"]) * 0.42,
                -0.08,
                0.08,
            )
        return np.clip(p * factor, 0, 0.94)

    def transition(
        self, start, end, v0, v1, a0, a1, clock, params, lead, trail, context
    ):
        gap = np.linalg.norm(end - start)
        pause = context.get("pause", 0.0) if self.wording else 0.0
        acceleration = None
        if self.anticipate and gap > 0.60 and not pause:
            # Preserve ordinary derivatives, but give contact impacts and very
            # tight reversals a separate flight boundary condition.
            acceleration = tuple(
                a if np.linalg.norm(a) < 310 else np.zeros(2) for a in (a0, a1)
            )
        row = flight(
            start,
            end,
            v0,
            v1,
            clock,
            params,
            lead,
            trail,
            acceleration=acceleration,
            prepare=pause,
        )
        times = np.asarray(row["samples"]["t_s"])
        accel = np.asarray(row["samples"]["accel_mm_s2"])
        row["samples"]["jerk_mm_s3"] = (
            np.gradient(accel, times, axis=0, edge_order=2).round(5).tolist()
        )
        if pause:
            row["phrase_prep_s"] = pause
        return row
