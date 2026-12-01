"""Saturating ballpoint contact, stock and dwell with a closed transfer gate."""

import numpy as np

from ..phase40.ink import reservoir


def profile(event, pen, absorption):
    rows = event["samples"]
    p, speed, t, tilt = [
        np.asarray(rows[key])
        for key in ("pressure_rel", "speed_mm_s", "t_s", "tilt_from_normal_deg")
    ]
    # A ball has bounded contact area at working loads. At lift both the
    # radius and the transferable stock go to zero. No periodic texture term.
    active = event["state"] == "contact"
    load = np.maximum(0.0, p - pen.rolling_load * 0.026) * active
    gate = -np.expm1(-load / (pen.rolling_load * 0.31))
    rolling = np.sqrt(1.0 / (1.0 + speed / 23))
    contact = (load / (load + 0.085)) ** pen.footprint_exponent
    area = contact * gate**0.5
    width = pen.diameter_mm * area + pen.absorb_gain * absorption * rolling * gate
    stock = reservoir(t - t[0], gate, speed, pen)
    density = gate * (
        1.83
        + (pen.flow_stock * 2.1 * stock) / (1 + speed / 27) ** pen.velocity_exponent
    )
    density += gate * pen.absorb_gain * 7.5 * absorption * rolling
    spread = 1 + 0.080 * np.sin(np.radians(tilt)) ** 2 * gate
    return width, density, spread, 0.0
