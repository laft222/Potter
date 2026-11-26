"""Fixed-centerline ink ablations, dynamic capture fit, and paper comparisons."""

from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image

from ..data import Reference, read_json, write_json
from ..designed_hand.study import TARGET
from ..natural_hand.assets import acquire
from ..natural_hand.experiment import montage
from ..natural_hand.render import bounds, png
from ..natural_hand.render import raster as legacy
from ..phase312.glyphs import Hand
from ..phase312.page import configuration, document
from ..rhythm.experiment import recognition
from ..stroke_evaluate import export_csv
from .calibration import calibration, photo_crop, ridge_samples
from .export import save
from .ink import film, legacy_mean_width, raster, sample_distance
from .motion import motion

LABELS = {
    "A": "A   Phase 3.12",
    "B": "B   Continuous pressure",
    "C": "C   Speed only",
    "D": "D   Pressure and speed",
    "E": "E   Pen and paper",
    "F": "F   Captures and scans",
    "G": "G   Bounded calibration",
    "negative": "Exaggerated periodic control",
}
SCENARIOS = {
    "daily": (TARGET, "fluent", "horizontal"),
    "letter": (
        "佐藤さんへ\n先日は、お手紙をありがとうございました。\nまた近くに来たら、ぜひお会いしましょう。",
        "fluent",
        "horizontal",
    ),
    "note": (
        "朝のうちに本を返します。\n帰ったら机の上に手紙を置きます。",
        "quick",
        "horizontal",
    ),
    "vertical-letter": (
        "お手紙をありがとう。\n近くで会えますか。\nいつでもどうぞ。",
        "fluent",
        "vertical",
    ),
    "vertical-note": ("早めに村を出ます。\n川のそばで待ちます。", "quick", "vertical"),
    "pace": ("林の道を歩き、早めに河口に着きます。", "fluent", "horizontal"),
}


def metric(track, deposit):
    rows = track["events"]
    surfaces = [x for x in rows if x["state"] == "contact"]
    flights = [x for x in rows if x["state"] == "pen_up"]
    last_end = rows[-1]["samples"]["t_s"][-1]
    vectors = [np.asarray(x["samples"]["velocity_mm_s"]) for x in rows]
    speed = np.concatenate([x["samples"]["speed_mm_s"] for x in surfaces])
    curvature = np.concatenate(
        [np.abs(x["samples"]["curvature_mm_inv"]) for x in surfaces]
    )
    center_speed = []
    for e in surfaces:
        s = e["samples"]
        q = sample_distance(s["xy_mm"])
        progress = q / max(q[-1], 1e-9)
        center_speed.extend((0.16 < progress) & (progress < 0.83))
    high = (curvature > 0.76) & center_speed
    low = (curvature < 0.16) & center_speed
    ink = [r for r in deposit["events"]]
    width = np.concatenate([row["width_mm"] for row in ink])
    density = np.concatenate([row["optical_density"] for row in ink])
    return {
        "contacts": len(surfaces),
        "pen_up": len(flights),
        "duration_s": last_end,
        "max_boundary_xy_gap_mm": max(
            np.linalg.norm(
                np.asarray(a["samples"]["xy_mm"][-1]) - b["samples"]["xy_mm"][0]
            )
            for a, b in pairwise(rows)
        ),
        "max_boundary_velocity_gap_mm_s": max(
            np.linalg.norm(a[-1] - b[0]) for a, b in pairwise(vectors)
        ),
        "chord_error_bound_mm": max(x["curve_error_bound_mm"] for x in surfaces),
        "contact_speed_p95_mm_s": float(np.quantile(speed, 0.95)),
        "median_fast_turn_mm_s": float(np.median(speed[high])) if high.any() else None,
        "median_low_curvature_mm_s": float(np.median(speed[low]))
        if low.any()
        else None,
        "width_mean_mm": deposit["mean_width_mm"],
        "width_p10_mm": float(np.quantile(width, 0.10)),
        "width_p90_mm": float(np.quantile(width, 0.90)),
        "density_p10": float(np.quantile(density, 0.10)),
        "density_p90": float(np.quantile(density, 0.90)),
    }


def paper_compare(out, ref, phase, setting, fit, sources, scale, absorption):
    data = read_json(sources / "manifest.json")
    item = data["pages"]["63"]["polygons"][0]
    photo, domain = photo_crop(sources / "63.jpg", item["polygon"])
    original = photo.copy()
    original.thumbnail((1380, 230))
    shaping, layout, style, _ = phase
    text = item["text"]
    page = document(Hand(ref, style, shaping), text, layout)
    frame = bounds(page)
    track = motion(page, setting, fit)
    physical = film(
        track,
        "oil",
        "G",
        width_mm=legacy_mean_width(page, setting.mm_per_unit),
        absorption=absorption,
        calibration=fit,
    )
    old = legacy(page, scale, frame=frame)
    new = raster(track, physical, frame, scale)
    montage(
        [
            ("JaWildText / held writer, original paper", original),
            ("Phase 3.12 / same transcription", old),
            ("Phase 4.0 / same centerline, oil", new),
        ],
        out / "real-paper.png",
    )
    readings = []
    for name, sample, area in (
        ("photo-63", photo, domain),
        ("A", old, np.ones(old.size[::-1], dtype=bool)),
        ("G", new, np.ones(new.size[::-1], dtype=bool)),
    ):
        observed = ridge_samples(sample, area)
        if observed is None:
            continue
        widths, density = observed
        for signal, values in (("width", widths), ("density", density)):
            p10, mid, p90 = np.quantile(values, (0.10, 0.50, 0.90))
            readings.append(
                {
                    "source": name,
                    "signal": signal,
                    "ridge_points": len(values),
                    "p10_over_median": float(p10 / mid),
                    "p90_over_median": float(p90 / mid),
                }
            )
    export_csv(out / "same-text-paper-metrics.csv", readings)


def plot_traces(out, track, oil, gel):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Select one clearly curved event and its following flight; the gesture is shown in XY.
    contact_ids = [n for n, e in enumerate(track["events"]) if e["state"] == "contact"]
    chosen = max(
        contact_ids,
        key=lambda n: (
            float(np.max(np.abs(track["events"][n]["samples"]["curvature_mm_inv"])))
            * min(track["events"][n]["length_mm"], 4.0)
        ),
    )
    event = track["events"][chosen]
    s = event["samples"]
    follow = track["events"][chosen + 1]["samples"]
    time = np.asarray(s["t_s"]) - s["t_s"][0]
    air = np.asarray(follow["t_s"]) - s["t_s"][0]
    o = next(r for r in oil["events"] if r["event"] == chosen)
    g = next(r for r in gel["events"] if r["event"] == chosen)
    fig, axes = plt.subplots(
        6,
        1,
        figsize=(10.4, 7.05),
        sharex=False,
        gridspec_kw={"height_ratios": [1.5, 1, 1, 1, 1, 1]},
    )
    xy = np.asarray(s["xy_mm"])
    move = np.asarray(follow["xy_mm"])
    axes[0].plot(*xy.T, color="#305f61", lw=2)
    axes[0].plot(*move.T, color="#b78162", ls="--", lw=1)
    axes[0].scatter(*xy[0], s=18, color="#a04b34")
    axes[0].set_title(
        f"One contact ({event['ending']}) and the following minimum-jerk pen-up"
    )
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].invert_yaxis()
    axes[0].set_ylabel("XY (mm)")
    axes[1].plot(time, s["pressure_rel"], color="#305f61", label="Contact")
    axes[1].plot(air, follow["pressure_rel"], ls="--", color="#b78162", label="Pen up")
    axes[1].set_ylabel("Rel. load")
    axes[1].legend(loc="upper right", frameon=False, ncol=2)
    axes[2].plot(time, s["speed_mm_s"], color="#305f61")
    axes[2].plot(air, follow["speed_mm_s"], ls="--", color="#b78162")
    axes[2].set_ylabel("Speed (mm/s)")
    for ax, key, label in (
        (axes[3], "width_mm", "Width (mm)"),
        (axes[4], "optical_density", "Optical depth"),
    ):
        ax.plot(time, o[key], color="#222222", label="Oil")
        ax.plot(time, g[key], color="#264b81", ls="--", label="Gel")
        ax.set_ylabel(label)
        ax.legend(loc="upper right", frameon=False, ncol=2)
    axes[5].plot(time, np.abs(s["curvature_mm_inv"]), color="#a04b34")
    axes[5].set_ylabel("Curv. (1/mm)")
    axes[5].set_xlabel("Time from first contact (s)")
    for ax in axes[1:]:
        ax.set_xlim(float(time[0]), float(air[-1]))
        ax.axvline(time[-1], ls=":", color="#7b8582")
        ax.grid(axis="y", alpha=0.24)
    fig.tight_layout()
    fig.savefig(out / "time-series.png", dpi=155)
    plt.close(fig)


def magnify(out, name, panels, frac=0.58):
    images = []
    for label, image in panels:
        width = min(image.width, max(155, int(image.width * frac)))
        high = min(image.height, max(52, int(image.height * 0.24)))
        expanded = image.crop((0, 0, width, high)).resize(
            (width * 2, high * 2), Image.Resampling.NEAREST
        )
        images.append((label, expanded))
    montage(images, out / f"{name}.png")


def gestures(out, track):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(11.4, 4.35), sharex="col", sharey="row")
    for col, ending in enumerate(("stop", "sweep", "hook", "dot")):
        samples = [e for e in track["events"] if e.get("ending") == ending]
        if samples:
            event = max(samples, key=lambda e: e["length_mm"])
            trace = event["samples"]
            time = np.asarray(trace["t_s"]) - trace["t_s"][0]
            axes[0, col].plot(time, trace["speed_mm_s"], color="#305f61")
            axes[1, col].plot(time, trace["pressure_rel"], color="#a04b34")
        axes[0, col].set_title(ending.title())
        axes[1, col].set_xlabel("Time (s)")
        for ax in axes[:, col]:
            ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("Speed (mm/s)")
    axes[1, 0].set_ylabel("Relative load")
    fig.tight_layout()
    fig.savefig(out / "gesture-timing.png", dpi=142)
    plt.close(fig)


def distribution(out, ink_rows, pressure_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.7))
    colors = {"train": "#305f61", "hold": "#a04b34"}
    for name in ("train", "hold"):
        data = [r for r in ink_rows if r["split"] == name]
        axs[0].scatter(
            [r["width_p90_px"] / r["width_p50_px"] for r in data],
            [r["relative_density_p90"] / r["relative_density_p50"] for r in data],
            label=name,
            color=colors[name],
            alpha=0.73,
        )
    axs[0].set_xlabel("Native scan width p90 / p50")
    axs[0].set_ylabel("Native scan density p90 / p50")
    axs[0].set_title("JaWildText manuscript lines")
    axs[0].legend(frameon=False)
    p = [r for r in pressure_rows if r["split"] == "hold"]
    x = np.arange(len(p))
    axs[1].bar(
        x - 0.17,
        [r["constant_pressure_mae"] for r in p],
        0.34,
        label="constant",
        color="#acb9b1",
    )
    axs[1].bar(
        x + 0.17,
        [r["fit_pressure_mae"] for r in p],
        0.34,
        label="ridge",
        color="#305f61",
    )
    axs[1].set_xticks(x, [r["session"] for r in p])
    axs[1].set_ylabel("Relative pressure MAE")
    axs[1].set_title("Independent S-Pen capture sessions")
    axs[1].legend(frameon=False)
    for ax in axs:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "captured-data.png", dpi=156)
    plt.close(fig)


def study(out, settings, drawing, ocr, ndl):
    out.mkdir(parents=True, exist_ok=True)
    sources = Path("runs/phase3.0/sources")
    fit, captures, photos = calibration(Path("runs/phase4.0/sources"), sources)
    write_json(out / "calibration.json", fit)
    export_csv(out / "pressure-fit.csv", captures)
    export_csv(out / "photo-fit.csv", photos)
    distribution(out, photos, captures)
    phase = configuration("phase312.toml")
    options, layout, _, _ = phase
    scale, absorption = drawing["scale"], drawing["paper_absorption"]
    tasks = []
    data = []
    with Reference("data/kanjivg.zip") as ref:
        hands = {style: Hand(ref, style, options) for style in ("fluent", "quick")}
        for name, (text, style, direction) in SCENARIOS.items():
            page = (
                read_json(Path("docs/phase3.12-results/fluent.json"))
                if name == "daily"
                else document(hands[style], text, layout, direction=direction)
            )
            base = motion(page, settings)
            learned = motion(page, settings, fit)
            assert base["centerline_sha256"] == learned["centerline_sha256"]
            width = legacy_mean_width(page, settings.mm_per_unit)
            frame = bounds(page)
            old = legacy(page, scale, frame=frame)
            cases = [("A", old)]
            variants = (
                ("B", "C", "D", "E", "F", "G", "negative")
                if name == "daily"
                else ("E", "G")
            )
            results = {}
            for model in variants:
                stream = learned if model in {"F", "G"} else base
                deposit = film(
                    stream,
                    "oil",
                    model,
                    width_mm=width,
                    absorption=absorption,
                    calibration=fit,
                )
                im = raster(stream, deposit, frame, scale)
                results[model] = deposit
                cases.append((model, im))
                data.append(
                    {
                        "case": name,
                        "method": model,
                        "tool": "oil",
                        "centerline_sha256": stream["centerline_sha256"],
                        **metric(stream, deposit),
                    }
                )
            compare = results["G"]
            pen = film(
                learned,
                "gel",
                "G",
                width_mm=width,
                absorption=absorption,
                calibration=fit,
            )
            gel_image = raster(learned, pen, frame, scale)
            if name in {"daily", "note"}:
                png(gel_image, out / f"{name}-gel.png")
            for tag, im in cases:
                png(im, out / f"{name}-{tag}.png")
                if name in {"daily", "pace", "note", "letter"} and tag in {
                    "A",
                    "E",
                    "G",
                    "negative",
                }:
                    tasks.append((f"{name}-{tag}", text, direction == "vertical"))
            montage(
                [(LABELS[tag], im) for tag, im in cases if tag in {"A", "E", "G"}]
                + [("Gel / same motion", gel_image)],
                out / f"{name}.png",
            )
            if name == "daily":
                montage([(LABELS[tag], im) for tag, im in cases], out / "ablations.png")
                magnify(
                    out,
                    "ink-closeup",
                    [
                        (LABELS[t], im)
                        for t, im in cases
                        if t in {"A", "D", "E", "F", "G", "negative"}
                    ],
                )
                montage(
                    [
                        ("Oil / same mean width", cases[-2][1]),
                        ("Gel / same mean width", gel_image),
                    ],
                    out / "pens.png",
                )
            if name == "pace":
                plot_traces(out, learned, compare, pen)
                gestures(out, learned)
                save(out, page, learned, compare, scale=scale, name="motion-example")
                save(out, None, learned, pen, scale=scale, name="motion-example-gel")
            data.append(
                {
                    "case": name,
                    "method": "G",
                    "tool": "gel",
                    "centerline_sha256": learned["centerline_sha256"],
                    **metric(learned, pen),
                }
            )
            print(
                name,
                len(learned["events"]),
                round(learned["events"][-1]["samples"]["t_s"][-1], 3),
                flush=True,
            )
        paper_compare(out, ref, phase, settings, fit, sources, scale, absorption)
    export_csv(out / "motion-metrics.csv", data)
    if ocr or ndl:
        assets = Path("runs/natural-hand/assets")
        acquire(assets, True)
        scores = recognition(tasks, out, assets, ndl=False)
        if ndl:
            extra = [
                t
                for t in tasks
                if t[0] in {"daily-A", "daily-G", "pace-A", "pace-G", "daily-negative"}
            ]
            scores.extend(
                r
                for r in recognition(extra, out, assets, ndl=True)
                if r["recognizer"] == "NDLOCR-Lite"
            )
        export_csv(out / "recognition.csv", scores)
