"""Reproduce Phase 8.0 ablations, galleries and capture holdout results."""

import argparse
import csv
import json
import tomllib
from collections import Counter
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..phase40.ink import film, raster, sample_distance
from ..phase40.motion import Settings as LegacySettings
from ..phase40.motion import motion as legacy_motion
from ..phase70.audit import geometry
from ..studio.service import Service
from .motion import Settings, motion
from .observed import fit
from .plan import build

LABELS = {
    "A": "A  Phase 3.12",
    "B": "B  Phase 7.0",
    "C": "C  Ink gate",
    "D": "D  Movement geometry",
    "E": "E  Contact and flight",
    "F": "F  Joint movement",
    "G": "G  S-Pen adjustment",
    "oil": "Oil, native",
    "gel": "Gel, native",
    "wave": "Exaggerated periodic control",
    "load": "Excessive contact load",
}
WHITE = (255, 255, 253)


def noop(*_):
    return None


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def json_write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")


def clean_page(service, text, engine, cfg):
    item = service.normalize({"text": text, "settings": cfg | {"glyph_engine": engine}})
    _, (pages, _) = service.pages(item, noop)
    if len(pages) != 1:
        raise ValueError("This study uses one page per fixed comparison")
    return item["settings"], pages[0]


def methods(service, text, cfg, selected, observed):
    out = {}
    cfg, direct = clean_page(service, text, "phase70", cfg)
    for name in selected:
        if name == "A":
            _, doc = clean_page(service, text, "phase312", cfg)
        elif name in {"D", "F", "G"}:
            _, doc = clean_page(service, text, "phase80", cfg)
        else:
            doc = direct
        if name == "E":
            tags = service.shapers["phase80"].stroke_tags
            doc = {
                **doc,
                "glyphs": [
                    build(slot, tags(slot["character"]), cfg, geometry=False)
                    for slot in doc["glyphs"]
                ],
            }
        settings = LegacySettings(
            draw_speed_mm_s=cfg["draw_speed"],
            air_speed_mm_s=cfg["air_speed"],
            pressure_gain=cfg["pressure"],
            sweep_gain=cfg["sweep"],
            stop_gain=cfg["stop"],
            hook_gain=cfg["hook"],
        )
        if name in {"E", "F", "G"}:
            fitted = observed if name == "G" else None
            track = motion(
                doc,
                Settings(**asdict(settings), lift_gain=cfg["lift"]),
                observed=fitted,
            )
        else:
            track = legacy_motion(doc, settings)
        variant = "phase80" if name in {"C", "F", "G"} else "E"
        layer = film(track, "oil", variant, width_mm=cfg["width_mm"])
        out[name] = (doc, track, layer)
    return out


def bounds(trials, index=None):
    samples = []
    for doc, _, _ in trials.values():
        slots = doc["glyphs"] if index is None else (doc["glyphs"][index],)
        samples.extend(
            np.asarray(s["cubics"]).reshape(-1, 2)
            for glyph in slots
            for s in glyph["strokes"]
        )
    points = np.concatenate(samples)
    return (np.floor(points.min(0) - 10), np.ceil(points.max(0) + 10))


def font(size):
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size
    )


def stack(tiles, path, columns):
    width = max(im.width for _, im in tiles) + 24
    height = max(im.height for _, im in tiles) + 36
    space = Image.new(
        "RGB",
        (width * columns, height * ((len(tiles) + columns - 1) // columns)),
        "#eeeee8",
    )
    draw = ImageDraw.Draw(space)
    for i, (label, im) in enumerate(tiles):
        x, y = (i % columns) * width, (i // columns) * height
        draw.text((x + 10, y + 4), label, font=font(17), fill="#293e46")
        space.paste(im, (x + 10, y + 29))
    space.thumbnail((2200, 2050), Image.Resampling.LANCZOS)
    space.save(path, optimize=True)


def gallery(variants, path, scale, columns):
    frame = bounds(variants)
    tiles = [
        (LABELS[name], raster(track, layer, frame, scale))
        for name, (_, track, layer) in variants.items()
    ]
    stack(tiles, path, columns)


def stroke_rows(variants, scenario):
    rows = []
    nearest = {}
    base = variants.get("B")
    if base and "F" in variants:
        for glyph, changed in zip(
            base[0]["glyphs"], variants["F"][0]["glyphs"], strict=True
        ):
            curves = tuple(np.asarray(s["cubics"]) for s in glyph["local"])
            revised = tuple(np.asarray(s["cubics"]) for s in changed["local"])
            nearest[glyph["index"]] = geometry(revised, curves) if curves else {}
    for name, (doc, track, layer) in variants.items():
        ink = {row["event"]: row for row in layer["events"]}
        for i, row in enumerate(track["events"]):
            if row["state"] != "contact":
                continue
            slot_idx, j = row["refs"][0]
            glyph = doc["glyphs"][slot_idx]
            samples, deposit = row["samples"], ink[i]
            speed = np.asarray(samples["speed_mm_s"])
            p = np.asarray(samples["pressure_rel"])
            w = np.asarray(deposit["width_mm"])
            optical = np.asarray(deposit["optical_density"])
            dist = sample_distance(samples["xy_mm"])
            if dist[-1] < 1e-9:
                dist = np.asarray(samples["t_s"]) - samples["t_s"][0]
            q = dist / dist[-1]
            near_end = float(np.interp(0.95, q, w))
            kick = np.linalg.norm(row["samples"]["velocity_mm_s"][-1])
            gap = np.linalg.norm(
                np.subtract(
                    row["samples"]["velocity_mm_s"][-1],
                    track["events"][i + 1]["samples"]["velocity_mm_s"][0],
                )
            )
            assessment = nearest.get(glyph["index"], {}) if name == "F" else {}
            rows.append(
                {
                    "scenario": scenario,
                    "method": name,
                    "character": glyph["character"],
                    "position": glyph["index"],
                    "stroke": j + 1,
                    "goal": row.get("movement_goal", row["ending"]),
                    "plan": glyph["local"][j]
                    .get("movement", {})
                    .get("geometry", "seed"),
                    "seconds": round(samples["t_s"][-1] - samples["t_s"][0], 6),
                    "exit_speed_mm_s": round(float(kick), 5),
                    "peak_pressure": round(float(p.max()), 5),
                    "width_at_95pct_mm": round(near_end, 5),
                    "exit_width_mm": float(w[-1]),
                    "exit_density": float(optical[-1]),
                    "peak_speed_mm_s": round(float(speed.max()), 5),
                    "ink_width_mean_mm": layer["mean_width_mm"],
                    "exit_velocity_discontinuity": round(float(gap), 7),
                    "lost_contacts": assessment.get("lost_contacts"),
                    "added_contacts": assessment.get("added_contacts"),
                }
            )
    return rows


def view_close(variants, out):
    names = ("B", "C", "D", "E", "F")
    chosen = "一小木永の"
    tiles = []
    for char in chosen:
        index = next(
            i
            for i, g in enumerate(variants["B"][0]["glyphs"])
            if g["character"] == char
        )
        frame = bounds(variants, index)
        for name in names:
            _, track, layer = variants[name]
            keep = {
                i
                for i, e in enumerate(track["events"])
                if e.get("refs", [[-1]])[0][0] == index
            }
            fixed = {
                **layer,
                "events": [r for r in layer["events"] if r["event"] in keep],
            }
            tiles.append((f"{char}  {name}", raster(track, fixed, frame, 4.2)))
    stack(tiles, out / "endings.png", len(names))


def traces(variants, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 3, figsize=(12, 8), dpi=145, layout="constrained")
    targets = (("一", 0, "Stop"), ("小", 0, "Hook"), ("木", 3, "Right sweep"))
    rows = []
    for column, (char, j, title) in enumerate(targets):
        for name, color in (
            ("B", "#aaa39a"),
            ("C", "#977a66"),
            ("E", "#416c93"),
            ("F", "#29634f"),
            ("G", "#b05436"),
        ):
            doc, track, layer = variants[name]
            index = next(
                i for i, g in enumerate(doc["glyphs"]) if g["character"] == char
            )
            i, e = next(
                (i, e)
                for i, e in enumerate(track["events"])
                if (index, j) in map(tuple, e.get("refs", ()))
            )
            s = e["samples"]
            end = s["t_s"][-1] - s["t_s"][0]
            air = track["events"][i + 1]["samples"]
            deposit = next(r for r in layer["events"] if r["event"] == i)
            # Contact follows the solid line. Air follows the dashed line.
            axes[0, column].set_title(title)
            t = np.asarray(s["t_s"]) - s["t_s"][0]
            ta = np.asarray(air["t_s"]) - s["t_s"][0]
            ax_data = [
                (s["pressure_rel"], air["pressure_rel"]),
                (s["speed_mm_s"], air["speed_mm_s"]),
                (
                    np.linalg.norm(s["accel_mm_s2"], axis=1),
                    np.linalg.norm(air["accel_mm_s2"], axis=1),
                ),
                (deposit["width_mm"], np.zeros(len(ta))),
            ]
            for line, (down, up) in enumerate(ax_data):
                axis = axes[line, column]
                axis.plot(t, down, color=color, label=name, linewidth=1.1)
                axis.plot(ta, up, color=color, linestyle="--", linewidth=0.9)
                axis.axvline(end, color=color, alpha=0.19, linewidth=0.7)
                axis.grid(alpha=0.16)
            for rank, time in enumerate(t):
                rows.append(
                    {
                        "method": name,
                        "character": char,
                        "state": "contact",
                        "t_s": time,
                        "pressure": ax_data[0][0][rank],
                        "speed": ax_data[1][0][rank],
                        "acceleration": ax_data[2][0][rank],
                        "width": ax_data[3][0][rank],
                    }
                )
            for rank, time in enumerate(ta):
                rows.append(
                    {
                        "method": name,
                        "character": char,
                        "state": "pen_up",
                        "t_s": time,
                        "pressure": 0,
                        "speed": ax_data[1][1][rank],
                        "acceleration": ax_data[2][1][rank],
                        "width": 0,
                    }
                )
    for coordinate, label in enumerate(
        ("Relative pressure", "Speed mm/s", "Acceleration mm/s²", "Width mm")
    ):
        axes[coordinate, 0].set_ylabel(label)
    for axis in axes[-1]:
        axis.set_xlabel("Time from contact onset [s]")
    axes[0, 2].legend(loc="upper right", fontsize=7, ncols=2)
    fig.savefig(out / "time-series.png")
    plt.close(fig)
    csv_write(out / "time-series.csv", rows)


def animation(trial, out):
    _doc, track, layer = trial
    frame = bounds({"F": trial})
    lo, hi = np.asarray(frame)
    factor = 4
    size = np.ceil((hi - lo) * factor).astype(int) + [26, 52]
    events = track["events"]
    duration = events[-1]["samples"]["t_s"][-1]
    frames = []
    ink = {row["event"]: row for row in layer["events"]}
    for t in np.linspace(0, duration, 74):
        image = Image.new("RGB", tuple(size), WHITE)
        draw = ImageDraw.Draw(image)
        cursor = None
        for i, event in enumerate(events):
            s = event["samples"]
            if s["t_s"][0] > t:
                break
            n = min(len(s["t_s"]), np.searchsorted(s["t_s"], t, side="right"))
            xy = (np.asarray(s["xy_mm"][:n]) * 10 - lo) * factor + [13, 9]
            cursor = xy[-1], event["state"]
            if i not in ink:
                if i == len(events) - 1 or s["t_s"][-1] >= t:
                    draw.line(list(map(tuple, xy)), fill="#ad5a3e", width=2)
                continue
            row = ink[i]
            for j, (a, b) in enumerate(pairwise(xy)):
                width = 0.5 * (row["width_mm"][j] + row["width_mm"][j + 1])
                depth = 0.5 * (
                    row["optical_density"][j] + row["optical_density"][j + 1]
                )
                if width > 0.002 and depth > 0.005:
                    gray = int(255 * np.exp(-depth))
                    draw.line(
                        [tuple(a), tuple(b)],
                        fill=(gray, gray, gray),
                        width=max(1, round(width * 40)),
                    )
        if cursor:
            (x, y), state = cursor
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline="#2d6958", width=2)
            draw.text(
                (11, size[1] - 30),
                f"{t:.2f} s  /  {state}",
                font=font(15),
                fill="#293e46",
            )
        frames.append(image)
    frames[0].save(
        out / "stroke-animation.gif",
        save_all=True,
        append_images=frames[1:],
        duration=58,
        loop=0,
        optimize=True,
    )


def summary(rows):
    result = {}
    for name in "ABCDEFG":
        values = [r for r in rows if r["scenario"] == "focus" and r["method"] == name]
        if not values:
            continue
        grouped = Counter(row["plan"] for row in values)
        geometry_flags = {
            (r["position"], r["character"])
            for r in values
            if r["lost_contacts"] or r["added_contacts"]
        }
        groups = {}
        for goal in sorted({r["goal"] for r in values}):
            subset = [r for r in values if r["goal"] == goal]
            groups[goal] = {
                "count": len(subset),
                "median_exit_mm_s": round(
                    float(np.median([r["exit_speed_mm_s"] for r in subset])), 4
                ),
                "median_width_at_95pct_mm": round(
                    float(np.median([r["width_at_95pct_mm"] for r in subset])), 4
                ),
            }
        result[name] = {
            "contacts": len(values),
            "moving_exits": sum(r["exit_speed_mm_s"] > 1 for r in values),
            "no_ink_at_exit": sum(
                r["exit_density"] == 0 and r["exit_width_mm"] == 0 for r in values
            ),
            "continuous_exit_velocity": max(
                r["exit_velocity_discontinuity"] for r in values
            ),
            "contacts_review_glyphs": len(geometry_flags),
            "geometry": dict(grouped),
            "goals": groups,
        }
    return result


def compare_paper(service, source, cfg, observed, out):
    if not (source / "63.jpg").is_file() or not (source / "manifest.json").is_file():
        return
    from ..phase40.calibration import photo_crop

    annotation = json.loads((source / "manifest.json").read_text())["pages"]["63"][
        "polygons"
    ][0]
    photo, _ = photo_crop(source / "63.jpg", annotation["polygon"])
    photo.thumbnail((1450, 165), Image.Resampling.LANCZOS)
    variants = methods(service, annotation["text"], cfg, "BFG", observed)
    frame = bounds(variants)
    images = [("JaWildText 63 / source photograph", photo)]
    images.extend(
        (LABELS[key], raster(track, ink, frame, 1.7))
        for key, (_, track, ink) in variants.items()
    )
    stack(images, out / "paper.png", 1)


def rejected_gallery(variants, out):
    chosen = []
    for i, glyph in enumerate(variants["F"][0]["glyphs"]):
        decisions = [
            s["movement"]["reason"] for s in glyph["local"] if s["movement"]["reason"]
        ]
        if decisions:
            chosen.append((i, glyph["character"], decisions[0]))
    if not chosen:
        return
    tiles = []
    for i, char, reason in chosen[:6]:
        frame = bounds(variants, i)
        for method in ("B", "F"):
            _, track, layer = variants[method]
            events = {
                j
                for j, e in enumerate(track["events"])
                if e.get("refs", [[-1]])[0][0] == i
            }
            isolated = {
                **layer,
                "events": [row for row in layer["events"] if row["event"] in events],
            }
            tiles.append(
                (f"{char} {method}  {reason}", raster(track, isolated, frame, 3.8))
            )
    stack(tiles, out / "rejected.png", 2)
    json_write(
        out / "rejected.json",
        [{"character": char, "reason": reason} for _, char, reason in chosen],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("phase80.toml"))
    parser.add_argument("--out", type=Path, default=Path("runs/phase8.0"))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    study = config["study"]
    root = args.config.resolve().parent
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    observed, sessions = fit(root / study["captures"])
    csv_write(out / "observed-holdout.csv", sessions)
    json_write(out / "observed-model.json", observed)
    cfg = {
        "paper": "A4",
        "variation": 0,
        "size": study["size_mm"],
        "width_mm": study["matched_width_mm"],
        "ruling": "none",
    }
    with_service = Service(root / study["studio"])
    try:
        focus = methods(with_service, study["focus"], cfg, "ABCDEFG", observed)
        assert len({focus[k][1]["centerline_sha256"] for k in "BCE"}) == 1
        assert focus["B"][1] == focus["C"][1]
        assert len({focus[k][1]["centerline_sha256"] for k in "DFG"}) == 1
        assert focus["B"][1]["centerline_sha256"] != focus["F"][1]["centerline_sha256"]
        gallery(focus, out / "normal-size.png", 1.42, 1)
        view_close(focus, out)
        traces(focus, out)
        rows = stroke_rows(focus, "focus")
        json_write(out / "summary.json", summary(rows))
        print(json.dumps(summary(rows), ensure_ascii=False), flush=True)
        if args.pilot:
            csv_write(out / "strokes.csv", rows)
            return
        hold = methods(with_service, study["holdout"], cfg, "BF", observed)
        rows.extend(stroke_rows(hold, "holdout"))
        gallery(hold, out / "held.png", 1.8, 1)
        rejected_gallery(focus, out)
        compare_paper(with_service, root / study["paper_source"], cfg, observed, out)
        sample = methods(with_service, "永", cfg, "BFG", observed)
        animation(sample["F"], out)
        json_write(out / "example-motion.json", sample["F"][1])
        json_write(out / "example-film.json", sample["F"][2])
        changed = sample["F"]
        native = {
            tool: (changed[0], changed[1], film(changed[1], tool, "phase80"))
            for tool in ("oil", "gel")
        }
        gallery(native, out / "pens.png", 5.4, 2)
        contrast = methods(with_service, "小木永", cfg, "BF", observed)
        doc, track, _layer = contrast["F"]
        alternate = json.loads(json.dumps(track))
        for event in alternate["events"]:
            if event["state"] == "contact":
                p = np.asarray(event["samples"]["pressure_rel"])
                event["samples"]["pressure_rel"] = np.where(p > 0, 0.99, 0).tolist()
        alternate["motion_sha256"] = "study-excessive-pressure"
        contrast["wave"] = (
            doc,
            track,
            film(track, "oil", "negative", width_mm=cfg["width_mm"]),
        )
        contrast["load"] = (
            doc,
            alternate,
            film(alternate, "oil", "phase80", width_mm=cfg["width_mm"]),
        )
        gallery(contrast, out / "controls.png", 3.2, 2)
        for key, item in config["documents"].items():
            variants = methods(
                with_service,
                item["text"],
                cfg | {"direction": item.get("direction", "horizontal")},
                "ABF",
                observed,
            )
            gallery(variants, out / f"{key}.png", 1.15, 1 if key == "long" else 3)
            rows.extend(stroke_rows(variants, key))
            print(f"rendered {key}", flush=True)
        csv_write(out / "strokes.csv", rows)
    finally:
        with_service.close()


if __name__ == "__main__":
    main()
