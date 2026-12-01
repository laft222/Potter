"""Speed-conditioned transfer with a bounded rolling deposit per unit distance."""

import numpy as np

from ..phase40.ink import reservoir
from ..phase80.ink import profile as parent


def profile(event, pen, absorption):
    width, optical, spread, grain = parent(event, pen, absorption)
    samples = event["samples"]
    t = np.asarray(samples["t_s"])
    speed = np.asarray(samples["speed_mm_s"])
    p = np.asarray(samples["pressure_rel"])
    tangent = np.asarray(samples["heading_deg"])
    shaft = np.asarray(samples["azimuth_deg"])
    loaded = -np.expm1(
        -np.maximum(p - pen.rolling_load * 0.026, 0) / (pen.rolling_load * 0.25)
    )
    stock = reservoir(t - t[0], loaded, speed, pen)
    # Rolling supplies ink with distance; dwell adds a limited contribution at
    # low speed. Oil and gel keep their different reservoir and absorption.
    slip = np.tanh(speed / 46)
    dwell = 1 / (1 + speed / 14)
    direction = np.cos(np.radians(tangent - shaft)) ** 2
    width *= 1 + pen.absorb_gain * 1.9 * dwell - 0.077 * slip * (1 - stock)
    deposit_per_mm = (
        0.88
        + 0.13 * stock
        + (0.09 + 1.4 * pen.absorb_gain) * dwell
        - (0.12 + 0.11 * pen.velocity_exponent) * slip
        + 0.016 * direction
    )
    return width, optical * np.clip(deposit_per_mm, 0.77, 1.14), spread, grain
