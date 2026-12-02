"""Map a reusable motion stream to a pen-specific ink film and rasterize it."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from PIL import Image

MODES = ("B", "C", "D", "E", "F", "G", "negative", "phase80", "phase81", "uniform")


@dataclass(frozen=True)
class Pen:
    diameter_mm: float
    footprint_exponent: float
    rolling_load: float
    replenishment_s: float
    flow_stock: float
    velocity_exponent: float
    absorb_gain: float
    thin_grain: float
    pigment: tuple


PENS = {
    "oil": Pen(0.34, 1 / 3, 0.29, 0.021, 0.72, 0.19, 0.017, 0.048, (0.88, 0.93, 1.00)),
    "gel": Pen(0.40, 0.25, 0.17, 0.012, 0.84, 0.26, 0.027, 0.017, (0.96, 0.70, 0.51)),
}


def sample_distance(xy):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


def line_mean(values, distance):
    weights = np.diff(distance)
    return float(
        np.dot((values[1:] + values[:-1]) * 0.5, weights) / max(weights.sum(), 1e-9)
    )


def legacy_mean_width(document, mm_per_unit):
    from ..geometry import arc_samples

    numerator = total = 0.0
    stationary = []
    for g in document["glyphs"]:
        for stroke in g["strokes"]:
            s = sample_distance(arc_samples(np.asarray(stroke["cubics"]), 45))
            profile = np.interp(
                s / max(s[-1], 1e-9), [0, 0.22, 0.72, 1], stroke["width"]
            )
            numerator += line_mean(profile, s) * s[-1] * mm_per_unit
            total += s[-1]
            stationary.append(float(np.mean(profile)) * mm_per_unit)
    return numerator / total if total else float(np.mean(stationary))


def reservoir(t, transfer, speed, pen):
    volume = np.empty_like(t)
    volume[0] = 1.0
    for i, dt in enumerate(np.diff(t), 1):
        # Opening contact rolls ink into the footprint while contact spends it.
        loss = (3.0 + 9.0 * np.tanh(speed[i] / 35)) * transfer[i]
        replenish = 1 / pen.replenishment_s
        balance = replenish / (loss + replenish)
        volume[i] = balance + (volume[i - 1] - balance) * np.exp(
            -dt * (loss + replenish)
        )
    return volume


def profile(event, pen, variant, absorption, calibration=None):
    if variant == "phase80":
        from ..phase80.ink import profile as contact_profile

        return contact_profile(event, pen, absorption)
    if variant == "phase81":
        from ..phase81.ink import profile as rhythm_profile

        return rhythm_profile(event, pen, absorption)
    samples = event["samples"]
    xy = np.asarray(samples["xy_mm"])
    p, speed, t, tilt = [
        np.asarray(samples[k])
        for k in ("pressure_rel", "speed_mm_s", "t_s", "tilt_from_normal_deg")
    ]
    if variant == "uniform":
        return np.full(len(p), pen.diameter_mm), np.full(len(p), 2.62), 1.0, 0.0
    s = sample_distance(xy)
    ratio = s / max(s[-1], 1e-9)
    load = np.clip((p + 0.14) / 0.70, 0.11, 1.7)
    travel = 1 + speed / 34
    if variant in {"B", "C", "D", "negative"}:
        frac = np.ones_like(p)
        density = np.full(len(p), 2.62)
        if variant in {"B", "D"}:
            frac *= 0.72 + 0.28 * load**0.64
        if variant in {"C", "D"}:
            frac *= 0.85 + 0.22 / travel**0.45
            density *= 0.89 + 0.18 / travel**0.38
        if variant == "negative":
            frac *= 1 + 0.39 * np.sin(ratio * 35) + 0.15 * np.sin(ratio * 79)
            density *= 0.77 + 0.54 * np.sin(ratio * 39) ** 2
        return pen.diameter_mm * frac, density, 1.0, 0.0
    # The finite rolling ball bounds the load response. Dwell affects spreading
    # and stock, while pressure opens the transfer gate rather than scaling width.
    transfer = 0.77 + 0.23 * (1 - np.exp(-p / pen.rolling_load))
    contact = 0.26 + 0.74 * load**pen.footprint_exponent
    contact = np.clip(contact, 0.62, 1.17)
    dwell = np.sqrt(1 / (1 + speed / 15))
    width = pen.diameter_mm * contact + pen.absorb_gain * absorption * dwell
    stock = reservoir(t - t[0], transfer, speed, pen)
    optical = 2.0 + 1.38 * pen.flow_stock * (
        transfer * stock / travel**pen.velocity_exponent
    )
    optical *= 0.86 + 0.14 * load**0.30
    if variant == "F" and calibration is not None:
        # A photo-derived luminance slope includes capture and extraction effects.
        coef = float(calibration["ink_relative_slope"])
        length_width = line_mean(width, s)
        predicted = 1 + coef * (width / max(length_width, 1e-9) - 1)
        optical *= np.clip(predicted, 0.85, 1.12)
    elongation = 1 + 0.065 * np.sin(np.radians(tilt)) ** 2
    return width, optical, elongation, pen.thin_grain


def film(
    motion,
    tool="oil",
    variant="E",
    *,
    width_mm=None,
    absorption=0.82,
    calibration=None,
    check=None,
):
    if tool not in PENS or variant not in MODES:
        raise ValueError("Unknown pen or rendering model")
    if not np.isfinite(absorption) or absorption < 0:
        raise ValueError("Paper absorbency must be finite and nonnegative")
    if width_mm is not None and (not np.isfinite(width_mm) or width_mm <= 0):
        raise ValueError("Matched mean width must be finite and positive")
    pen = PENS[tool]
    out = []
    total = weighted = 0.0
    for index, event in enumerate(motion["events"]):
        if check is not None:
            check()
        if event["state"] != "contact":
            continue
        width, density, spread, grain = profile(
            event, pen, variant, absorption, calibration
        )
        s = sample_distance(event["samples"]["xy_mm"])
        out.append(
            {
                "event": index,
                "width_mm": width,
                "optical_density": density,
                "axis_ratio": spread,
                "grain": grain,
            }
        )
        weighted += line_mean(width, s) * s[-1]
        total += s[-1]
    mean = (
        weighted / total
        if total
        else float(np.mean([np.mean(row["width_mm"]) for row in out]))
        if out
        else pen.diameter_mm
    )
    multiplier = width_mm / mean if width_mm is not None and mean > 0 else 1.0
    for row in out:
        for key in ("axis_ratio", "width_mm", "optical_density"):
            value = np.asarray(row[key])
            row[key] = (
                (value * multiplier if key == "width_mm" else value).round(7).tolist()
            )
    return {
        "schema": "potter-ink-film/1",
        "tool": tool,
        "variant": variant,
        "source_centerline_sha256": motion["centerline_sha256"],
        "source_motion_sha256": motion["motion_sha256"],
        "mean_width_mm": round(mean * multiplier, 7),
        "width_scale": round(multiplier, 7),
        "pigment": pen.pigment,
        "calibration": "static relative optical density"
        if calibration and variant == "F"
        else None,
        "events": out,
    }


def grain_field(x, y):
    # A weak, fixed field in paper coordinates, shared by all contacts/drawings.
    a = np.sin(31.7 * x + 56.43 * y) * 1642.117
    b = np.sin(15.17 * x - 41.2 * y) * 592.611
    return ((a - np.floor(a)) + (b - np.floor(b))) - 1


def raster(motion, film, frame, scale=1.0, *, supersample=2, check=None):
    """Sweep a soft anisotropic footprint, union it within a stroke and
    accumulate separate visits as optical depth.
    """
    if motion["motion_sha256"] != film["source_motion_sha256"]:
        raise ValueError("Motion and deposition refer to different time series")
    lo, hi = map(np.asarray, frame)
    w, h = size = np.ceil((hi - lo) * scale).astype(int)
    if min(w, h) < 1 or max(w, h) > 5500 or w * h > 12_000_000:
        raise ValueError("Invalid image dimensions; split the input into smaller pages")
    mul = scale * supersample / motion["page_mm_per_unit"]
    pixels = np.zeros((h * supersample, w * supersample), np.float32)
    start = lo * motion["page_mm_per_unit"]
    for row in film["events"]:
        if check is not None:
            check()
        samples = motion["events"][row["event"]]["samples"]
        xy = np.asarray(samples["xy_mm"])
        radius = np.asarray(row["width_mm"]) * mul / 2
        depth = np.asarray(row["optical_density"])
        axes = np.broadcast_to(row["axis_ratio"], (len(radius),))
        azimuth = np.radians(np.asarray(samples["azimuth_deg"]))
        nodes = (xy - start) * mul
        halo = float(max(radius * axes)) + 2
        begin = np.maximum(0, np.floor(nodes.min(0) - halo)).astype(int)
        final = np.minimum(
            [pixels.shape[1], pixels.shape[0]], np.ceil(nodes.max(0) + halo)
        ).astype(int)
        if np.any(final <= begin):
            continue
        layer = np.zeros((final[1] - begin[1], final[0] - begin[0]), np.float32)
        # Within one visit the footprint is a union, independent of station density.
        for i, (a, b) in enumerate(pairwise(nodes)):
            rad = max(radius[i], radius[i + 1]) * max(axes[i], axes[i + 1]) + 1.5
            l = np.maximum(begin, np.floor(np.minimum(a, b) - rad)).astype(int)
            r = np.minimum(final, np.ceil(np.maximum(a, b) + rad)).astype(int)
            if np.any(r <= l):
                continue
            yy, xx = np.ogrid[l[1] : r[1], l[0] : r[0]]
            delta = b - a
            u = np.clip(
                ((xx + 0.5 - a[0]) * delta[0] + (yy + 0.5 - a[1]) * delta[1])
                / max(1e-8, np.dot(delta, delta)),
                0,
                1,
            )
            dx, dy = xx + 0.5 - (a[0] + u * delta[0]), yy + 0.5 - (a[1] + u * delta[1])
            theta = (azimuth[i] + azimuth[i + 1]) / 2
            ca, sa = np.cos(theta), np.sin(theta)
            d = np.hypot(
                (dx * ca + dy * sa) / ((axes[i] + axes[i + 1]) / 2), -dx * sa + dy * ca
            )
            reach = radius[i] + u * (radius[i + 1] - radius[i])
            coverage = np.clip((reach - d) * 0.88 + 0.54, 0, 1)
            pigment = (depth[i] + u * (depth[i + 1] - depth[i])) * coverage
            if row["grain"]:
                pigment *= 1 + row["grain"] * grain_field(
                    xx / mul + start[0], yy / mul + start[1]
                )
            window = layer[
                l[1] - begin[1] : r[1] - begin[1], l[0] - begin[0] : r[0] - begin[0]
            ]
            np.maximum(window, pigment, out=window)
        # Overlaid separate strokes darken with a bounded exposure.
        patch = pixels[begin[1] : final[1], begin[0] : final[0]]
        np.minimum(patch + layer, 4.8, out=patch)
    absorption = np.asarray(film["pigment"], dtype=np.float32)
    color = np.rint(255 * np.exp(-pixels[:, :, None] * absorption)).astype(np.uint8)
    return Image.fromarray(color).resize(tuple(size), Image.Resampling.LANCZOS)
