"""Check timing, conditional capture fit, and speed-dependent writing."""

import argparse
import json
import tomllib
from collections import Counter
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..geometry import arc_samples
from ..phase40.ink import film, raster, sample_distance
from ..phase70.audit import geometry
from ..phase80.motion import Settings, motion
from ..phase80.study import (
    animation,
    bounds,
    clean_page,
    csv_write,
    json_write,
    stack,
)
from ..studio.service import Service
from .motion import Policy
from .observed import fit, predictor
from .shape import plan_slot

LABELS = {
    "A": "A  Phase 8.0",
    "B": "B  Constant speed",
    "C": "C  Role profiles",
    "D": "D  Movement pulses",
    "E": "E  Dynamic geometry",
    "F": "F  Anticipated movement",
    "G": "G  Speed, load and ink",
    "H": "H  Conditional S-Pen",
    "I": "I  Integrated rhythm",
}


def noop(*_):
    return None


def place_variant(service, text, cfg, *, anticipate=True):
    if anticipate:
        return clean_page(service, text, "phase81", cfg | {"shape_mode": "dynamic"})[1]
    # Same pipeline and settings; override only the local anticipation policy.
    from ..studio.layout import paginate

    shaper = service.shapers["phase80"]

    class WithoutAnticipation:
        def shape_line(self, line, settings, edited, offset, check):
            spans = shaper.boundaries(line, settings["parser"])
            for slot in shaper.shape_line(line, settings, edited, offset, check):
                yield plan_slot(
                    slot, settings, slot["index"] - offset in spans, anticipate=False
                )

        boundaries = staticmethod(shaper.boundaries)

    item = service.normalize(
        {
            "text": text,
            "settings": cfg | {"glyph_engine": "phase81", "shape_mode": "dynamic"},
        }
    )
    return paginate(WithoutAnticipation(), item, noop)[0]


def trials(service, text, cfg, observed, modes="ABCDEFGHI"):
    cfg, base = clean_page(service, text, "phase80", cfg)
    settings = Settings(
        draw_speed_mm_s=cfg["draw_speed"],
        air_speed_mm_s=cfg["air_speed"],
        pressure_gain=cfg["pressure"],
        lift_gain=cfg["lift"],
        hook_gain=cfg["hook"],
        stop_gain=cfg["stop"],
        sweep_gain=cfg["sweep"],
    )
    a = motion(base, settings, audit=True)
    frozen, matched = {}, {}
    for e in a["events"]:
        if e["state"] == "contact":
            key = tuple(map(tuple, e["refs"]))
            s = e["samples"]
            frozen[key] = (s["arc_progress"], s["pressure_rel"])
            matched[key] = e["length_mm"] / (s["t_s"][-1] - s["t_s"][0])
    regular = Policy(anticipate=False, coordinated=False, wording=False, frozen=frozen)
    out = {}
    for name in modes:
        doc = base
        if name == "A":
            track = a
        else:
            spec = regular
            if name == "B":
                spec = replace(spec, profile="constant", constant_speed=matched)
            if name == "C":
                spec = replace(spec, profile="role")
            if name in "EFGHI":
                doc = place_variant(service, text, cfg, anticipate=name != "E")
                spec = replace(spec, anticipate=name != "E")
            if name in "GHI":
                spec = replace(spec, frozen=None, coordinated=True)
            if name == "H":
                spec = replace(spec, predictor=predictor(observed))
            if name == "I":
                spec = replace(spec, wording=True)
            track = motion(doc, settings, policy=spec)
        layer = film(
            track,
            "oil",
            "phase81" if name in "GHI" else "phase80",
            width_mm=cfg["width_mm"],
        )
        out[name] = (doc, track, layer)
    return out


def figures(variants, out, scale, columns, labels=LABELS):
    frame = bounds(variants)
    stack(
        [
            (labels[name], raster(track, layer, frame, scale))
            for name, (_, track, layer) in variants.items()
        ],
        out,
        columns,
    )


def contact_tensor(track):
    return [row for row in track["events"] if row["state"] == "contact"]


def audit(track, doc):
    rows = []
    for event in contact_tensor(track):
        samples = event["samples"]
        q = samples.get("arc_progress")
        if q is None or not event["length_mm"]:
            continue
        r = np.asarray(samples["requested_speed_mm_s"])
        a = np.asarray(samples["speed_mm_s"])
        cap = np.asarray(samples["capped_speed_mm_s"])
        raw = np.asarray(samples.get("curvature_shaped_speed_mm_s", cap))
        jerk = np.linalg.norm(samples["jerk_mm_s3"], axis=1)
        distance = sample_distance(samples["xy_mm"])
        t = np.asarray(samples["t_s"])
        pressure = samples["pressure_rel"]
        peak = np.argmax(a)
        load_peak = int(np.argmax(pressure))
        half_release = next(
            i
            for i in range(load_peak, len(pressure))
            if pressure[i] <= pressure[load_peak] * 0.5
        )
        v0 = event["refs"][0]
        char = doc["glyphs"][v0[0]]["character"]
        rows.append(
            {
                "character": char,
                "glyph_index": v0[0],
                "stroke": v0[1] + 1,
                "role": event["movement_goal"],
                "profile": event.get("movement_profile"),
                "length_mm": float(distance[-1]),
                "duration_s": float(t[-1] - t[0]),
                "demand_peak": float(r.max()),
                "shape_limited_peak": float(raw.max()),
                "curvature_capped_peak": float(cap.max()),
                "drawn_peak": float(a.max()),
                "drawn_peak_arc_fraction": q[peak],
                "drawn_peak_time_fraction": float((t[peak] - t[0]) / (t[-1] - t[0])),
                "drawn_exit": a[-1],
                "target_exit": event.get("requested_exit_speed_mm_s"),
                "late_delta": float(a[-1] - np.interp(0.82, q, a)),
                "load_peak_after_speed_peak_s": float(t[load_peak] - t[peak]),
                "half_load_release_after_speed_peak_s": float(
                    t[half_release] - t[peak]
                ),
                "curvature_speed_correlation": float(
                    np.corrcoef(np.abs(samples["curvature_mm_inv"]), a)[0, 1]
                )
                if np.std(samples["curvature_mm_inv"]) > 1e-8 and np.std(a) > 1e-8
                else 0.0,
                "jerk_p95": float(np.quantile(jerk, 0.95)),
            }
        )
    return rows


def summarize(variants, out):
    details = []
    rollups = {}
    for name, (doc, track, layer) in variants.items():
        records = audit(track, doc)
        details.extend({"method": name, **r} for r in records)
        groups = Counter(
            row["profile"]
            for row in records
            if row["role"] in {"left-sweep", "right-sweep"}
        )
        gaps = [
            np.linalg.norm(
                np.subtract(
                    a["samples"]["accel_mm_s2"][-1], b["samples"]["accel_mm_s2"][0]
                )
            )
            for a, b in pairwise(track["events"])
        ]
        rollups[name] = {
            "n": len(records),
            "peak_arc": float(
                np.median([r["drawn_peak_arc_fraction"] for r in records])
            ),
            "seconds": track["events"][-1]["samples"]["t_s"][-1],
            "moving_late": sum(r["late_delta"] > 1.0 for r in records),
            "mean_contact_mm_s": sum(r["length_mm"] for r in records)
            / sum(r["duration_s"] for r in records),
            "boundary_accel_jump_median": float(np.median(gaps)),
            "boundary_accel_near_continuity": sum(bool(x < 1.0) for x in gaps),
            "boundary_count": len(gaps),
            "jerk_p95_median": float(np.median([r["jerk_p95"] for r in records])),
            "width_mean": layer["mean_width_mm"],
            "sweep_profiles": dict(groups),
            "word_pauses": sum(bool(r.get("phrase_prep_s")) for r in track["events"]),
        }
    json_write(out / "summary.json", rollups)
    csv_write(out / "strokes.csv", details)


def shape_changes(low, high, out):
    a, b = low[0]["glyphs"], high[0]["glyphs"]
    rows = []
    tiles = []
    for one, two in zip(a, b, strict=True):
        reference = tuple(np.asarray(s["cubics"]) for s in one["local"])
        changed = tuple(np.asarray(s["cubics"]) for s in two["local"])
        if not reference:
            continue
        panel = Image.new("RGB", (156, 156), "#fffefa")
        canvas = ImageDraw.Draw(panel)
        canvas.rectangle((8, 8, 147, 147), outline="#e7e3de", width=1)
        for paths, color, width in ((reference, "#355f91", 5), (changed, "#aa562e", 2)):
            for path in paths:
                xy = arc_samples(path, 110) * 1.35 + 10
                canvas.line(list(map(tuple, xy)), fill=color, width=width)
        tiles.append((one["character"] + " · 28 / 93", panel))
        m = geometry(changed, reference)
        rows.append(
            {
                "character": one["character"],
                "changed": any(
                    not np.array_equal(x, y)
                    for x, y in zip(reference, changed, strict=True)
                ),
                "high_corners": sum(
                    s["movement"].get("rounded_corners", 0) for s in two["local"]
                ),
                "rejected": "|".join(
                    s["movement"].get("dynamic_rejected", "")
                    for s in two["local"]
                    if s["movement"].get("dynamic_rejected")
                ),
                **m,
            }
        )
    csv_write(out / "shape-changes.csv", rows)
    stack(tiles, out / "geometry-overlay.png", 5)


def color(v):
    stops = np.array(
        [[36, 57, 111], [63, 127, 148], [136, 166, 79], [206, 113, 49], [164, 50, 47]]
    )
    return tuple(
        int(np.interp(min(v, 90), np.linspace(0, 90, len(stops)), stops[:, i]))
        for i in range(3)
    )


def heat(variants, out):
    frame = np.array(bounds(variants))
    scale = 2
    size = np.ceil((frame[1] - frame[0]) * scale).astype(int)
    panels = []
    for name, (_, track, _) in variants.items():
        image = Image.new("RGB", tuple(size), "#fffefa")
        draw = ImageDraw.Draw(image)
        for stroke in contact_tensor(track):
            s = stroke["samples"]
            xy = (np.asarray(s["xy_mm"]) * 10 - frame[0]) * scale
            for i, (a, b) in enumerate(pairwise(xy)):
                draw.line([tuple(a), tuple(b)], fill=color(s["speed_mm_s"][i]), width=6)
        panels.append((f"{name}  blue 0  /  red 90+ mm/s", image))
    stack(panels, out, 1)


def waveforms(variants, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(7, 3, figsize=(12, 12), dpi=135, layout="constrained")
    scan = []
    for col, (ch, j, title) in enumerate(
        (("一", 0, "Stop"), ("小", 0, "Hook"), ("木", 3, "Right sweep"))
    ):
        for name, paint in (
            ("A", "#745949"),
            ("B", "#989386"),
            ("D", "#61829a"),
            ("I", "#265f50"),
        ):
            doc, track, layer = variants[name]
            index = next(i for i, g in enumerate(doc["glyphs"]) if g["character"] == ch)
            i, e = next(
                (i, e)
                for i, e in enumerate(track["events"])
                if (index, j) in map(tuple, e.get("refs", ()))
            )
            air = track["events"][i + 1]
            s = e["samples"]
            t = np.asarray(s["t_s"]) - s["t_s"][0]
            q = s["arc_progress"]
            ta = np.asarray(air["samples"]["t_s"]) - s["t_s"][0]
            dep = next(row for row in layer["events"] if row["event"] == i)
            accel = np.linalg.norm(s["accel_mm_s2"], axis=1)
            jerk = np.linalg.norm(s["jerk_mm_s3"], axis=1)
            data = (
                (q, s["speed_mm_s"]),
                (t, s["speed_mm_s"]),
                (t, accel),
                (t, jerk),
                (t, s["pressure_rel"]),
                (t, dep["width_mm"]),
                (t, dep["optical_density"]),
            )
            for r, (x, y) in enumerate(data):
                axes[r, col].plot(x, y, color=paint, label=name, lw=1.08)
                if r:
                    axes[r, col].axvline(t[-1], color=paint, alpha=0.22, lw=0.85)
                axes[r, col].grid(alpha=0.20)
            if name == "I":
                axes[0, col].plot(
                    q,
                    s["requested_speed_mm_s"],
                    color="#83592f",
                    ls="--",
                    lw=0.85,
                    label="request",
                )
                axes[0, col].plot(
                    q,
                    s["capped_speed_mm_s"],
                    color="#648373",
                    ls=":",
                    lw=1,
                    label="cap",
                )
                for r, k in ((1, "speed_mm_s"), (2, "accel_mm_s2"), (3, "jerk_mm_s3")):
                    u = air["samples"][k]
                    axes[r, col].plot(
                        ta,
                        u if r == 1 else np.linalg.norm(u, axis=1),
                        color=paint,
                        ls="--",
                        lw=0.9,
                    )
            for k in range(len(t)):
                scan.append(
                    {
                        "method": name,
                        "character": ch,
                        "progress": q[k],
                        "t_s": t[k],
                        "speed": s["speed_mm_s"][k],
                        "request": s["requested_speed_mm_s"][k],
                        "cap": s["capped_speed_mm_s"][k],
                        "pressure": s["pressure_rel"][k],
                        "width_mm": dep["width_mm"][k],
                        "optical_density": dep["optical_density"][k],
                        "accel_mm_s2": accel[k],
                        "jerk_mm_s3": jerk[k],
                    }
                )
        axes[0, col].set_title(title + " / arc progress")
        axes[-1, col].set_xlabel("Seconds from contact")
    for r, label in enumerate(
        (
            "Speed mm/s",
            "Speed mm/s",
            "Acceleration mm/s²",
            "Jerk mm/s³",
            "Relative load",
            "Width mm",
            "Optical density",
        )
    ):
        axes[r, 0].set_ylabel(label)
    axes[0, 2].legend(loc="upper left", fontsize=7, ncols=2)
    fig.savefig(out / "time-series.png")
    plt.close(fig)
    csv_write(out / "time-series.csv", scan)


def rhythm(variants, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, figsize=(12, 3.8), dpi=140, layout="constrained")
    for name, ax in zip("GI", axes, strict=True):
        track = variants[name][1]
        for event in track["events"]:
            s = event["samples"]
            t = s["t_s"]
            if event.get("phrase_prep_s"):
                ax.axvspan(t[0], t[-1], color="#e0af72", alpha=0.35)
            ax.plot(
                t,
                s["speed_mm_s"],
                color="#265f50" if event["state"] == "contact" else "#b3b8af",
                lw=0.85,
            )
        ax.set(
            xlim=(0, variants["I"][1]["events"][-1]["samples"]["t_s"][-1]),
            ylabel=f"{name} · mm/s",
        )
        ax.grid(alpha=0.15)
    axes[-1].set_xlabel(
        "Seconds · green: contact · grey: flight · amber: phrase preparation"
    )
    fig.savefig(out)
    plt.close(fig)


def reference_charts(table, controls, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3), dpi=130, layout="constrained")
    held = [row for row in table if row["split"] == "test"]
    x = np.arange(len(held))
    for ax, target in zip(axes[:2], ("speed", "pressure"), strict=True):
        for shift, key, label, color in (
            (-0.17, "global", "Global median", "#9c8874"),
            (0.17, "conditional", "Conditional", "#447565"),
        ):
            ax.bar(
                x + shift,
                [row[f"{key}_{target}_mae"] for row in held],
                0.31,
                label=label,
                color=color,
            )
        ax.set_xticks(x, [row["session"] for row in held])
        ax.set_title(f"S Pen holdout · {target}")
        ax.set_ylabel("Relative profile MAE")
        ax.legend(fontsize=8)
    a = axes[-1]
    for name, label, color in (
        ("B", "Constant", "#9c8874"),
        ("I", "Phase 8.1", "#447565"),
        ("rush", "Excessive drive", "#ab4842"),
        ("stall", "Artificial stall", "#576f95"),
    ):
        doc, track, _ = controls[name]
        index = next(g["index"] for g in doc["glyphs"] if g["character"] == "木")
        row = next(
            e for e in contact_tensor(track) if (index, 3) in map(tuple, e["refs"])
        )
        s = row["samples"]
        a.plot(s["arc_progress"], s["speed_mm_s"], label=label, color=color)
    a.set(xlabel="Arc progress", ylabel="Speed mm/s", title="Right sweep · controls")
    a.legend(fontsize=8)
    fig.savefig(out)
    plt.close(fig)


def paper_sample(service, source, cfg, model, out):
    if not all((source / name).is_file() for name in ("63.jpg", "manifest.json")):
        return
    from ..phase40.calibration import photo_crop

    record = json.loads((source / "manifest.json").read_text())["pages"]["63"][
        "polygons"
    ][0]
    photo, _ = photo_crop(source / "63.jpg", record["polygon"])
    photo.thumbnail((1450, 165), Image.Resampling.LANCZOS)
    variants = trials(service, record["text"], cfg, model, "AI")
    frame = bounds(variants)
    rows = [("JaWildText 63 / paper photograph", photo)]
    rows.extend(
        (LABELS[name], raster(track, layer, frame, 1.7))
        for name, (_, track, layer) in variants.items()
    )
    stack(rows, out, 1)


class Distorted(Policy):
    def pace(self, s, *args):
        speed, name, stages = super().pace(s, *args)
        q = s / s[-1]
        weight = (
            1 + 0.77 * np.exp(-(((q - 0.81) / 0.10) ** 2))
            if self.profile == "rush"
            else 1 - 0.86 * np.exp(-(((q - 0.64) / 0.13) ** 2))
        )
        stages["requested_speed_mm_s"] *= weight
        return speed * weight, name, stages


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("phase81.toml"))
    cli.add_argument("--out", type=Path, default=Path("runs/phase8.1"))
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    config = tomllib.loads(args.config.read_text())
    root = args.config.resolve().parent
    spec = config["study"]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    model, table = fit(root / spec["captures"])
    csv_write(out / "capture-holdout.csv", table)
    json_write(out / "capture-model.json", model)
    cfg = {
        "paper": "A4",
        "size": spec["size_mm"],
        "width_mm": spec["matched_width_mm"],
        "variation": 0,
        "ruling": "none",
    }
    service = Service(root / spec["studio"])
    try:
        initial = trials(service, spec["focus"], cfg, model)
        assert len({initial[k][1]["centerline_sha256"] for k in "ABCD"}) == 1
        assert len({initial[k][1]["centerline_sha256"] for k in "FGHI"}) == 1
        assert (
            initial["A"][1]["centerline_sha256"] != initial["I"][1]["centerline_sha256"]
        )
        summarize(initial, out)
        figures(initial, out / "ablations.png", 1.12, 1)
        heat({m: initial[m] for m in "ABI"}, out / "heatmap.png")
        waveforms(initial, out)
        if args.pilot:
            return
        levels = {}
        for pace in spec["speeds"]:
            levels[str(pace)] = trials(
                service, "一十永水木小手道の", cfg | {"draw_speed": pace}, model, "I"
            )["I"]
        figures(levels, out / "speeds.png", 1.65, 1, {k: k + " mm/s" for k in levels})
        shape_changes(
            levels[str(spec["speeds"][0])],
            levels[str(spec["speeds"][-1])],
            out,
        )
        unknown = trials(service, spec["holdout"], cfg, model, "AHI")
        figures(unknown, out / "held.png", 1.40, 1)
        sample = trials(service, "一小木永", cfg, model, "ABI")
        figures(sample, out / "endings.png", 3.2, 1)
        animation(sample["I"], out)
        doc, track, ink = sample["I"]
        json_write(out / "example-motion.json", track)
        json_write(out / "example-film.json", ink)
        controls = {"B": sample["B"], "I": sample["I"]}
        for name in ("rush", "stall"):
            motion_track = motion(doc, policy=Distorted(profile=name))
            controls[name] = (
                doc,
                motion_track,
                film(motion_track, "oil", "phase81", width_mm=cfg["width_mm"]),
            )
        controls["heavy"] = (
            doc,
            track,
            film(track, "oil", "negative", width_mm=cfg["width_mm"]),
        )
        figures(
            controls,
            out / "controls.png",
            2.1,
            1,
            LABELS
            | {
                "rush": "Excessive acceleration",
                "stall": "Artificial braking",
                "heavy": "Excessive ink fluctuation",
            },
        )
        reference_charts(table, controls, out / "reference-charts.png")
        materials = {
            f"{tool} · {label}": (
                doc,
                track,
                film(track, tool, "phase81", width_mm=width),
            )
            for label, width in (
                ("matched width", cfg["width_mm"]),
                ("native width", None),
            )
            for tool in ("oil", "gel")
        }
        figures(
            materials,
            out / "pens.png",
            2.65,
            2,
            {tool: tool.capitalize() for tool in materials},
        )
        paper_sample(
            service, root / spec["paper_source"], cfg, model, out / "paper.png"
        )
        for name, demo in config["documents"].items():
            pages = trials(
                service,
                demo["text"],
                cfg | {"direction": demo.get("direction", "horizontal")},
                model,
                "AGI",
            )
            figures(pages, out / (name + ".png"), 1.1, 1 if name == "long" else 3)
            if name == "memo":
                rhythm(pages, out / "rhythm.png")
            print(f"rendered {name}", flush=True)
    finally:
        service.close()


if __name__ == "__main__":
    main()
