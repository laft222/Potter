"""Generate matched layout and teacher-source comparisons and evaluation records."""

import argparse
import base64
import json
import tomllib
from hashlib import sha256
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_fill_holes, label
from scipy.spatial.distance import cdist

from ..geometry import arc_samples
from ..phase25.layout import optical_distance
from ..phase40.calibration import photo_crop
from ..phase40.ink import raster
from ..phase70.audit import geometry
from ..phase80.study import bounds, csv_write, json_write, stack
from ..studio.service import Service
from .glyphs import curve_set, role_partitions, teachers
from .spacing import MODES, learned


def noop(*_):
    pass


def layout_trial(service, text, cfg, occurrences=None):
    item = service.normalize(
        {"text": text, "settings": cfg, "occurrences": occurrences or {}}
    )
    key, (pages, _) = service.pages(item, noop)
    return item, key, pages


def sample(service, text, cfg, occurrences=None):
    item, key, pages = layout_trial(service, text, cfg, occurrences)
    doc = pages[0]
    track, _ = service.timed(doc, item["settings"], (key, 0), noop)
    _, (film, _) = service.deposited(track, item["settings"], noop)
    return doc, track, film


def report_fig(trials, out, *, columns=1, scale=1.5, frame=None):
    choices = {i: x[1] for i, x in enumerate(trials)}
    fixed = frame or bounds(choices)
    stack(
        [
            (name, raster(track, film, fixed, scale))
            for name, (_, track, film) in trials
        ],
        out,
        columns,
    )


def ink_center(glyph):
    pts = [arc_samples(path / 10, 30) for path in curve_set(glyph)]
    return np.concatenate(pts) if pts else None


def rectangles(trials, out, axis):
    frame = bounds({i: x[1] for i, x in enumerate(trials)})
    lo, _ = np.asarray(frame).reshape(2, 2)
    scale = 1.65
    tiles = []
    for title, (doc, track, film) in trials:
        image = raster(track, film, frame, scale).convert("RGB")
        draw = ImageDraw.Draw(image)
        for glyph in doc["glyphs"]:
            p = glyph.get("placement")
            boxes = [(glyph["box_mm"], "#af7250")]
            if p:
                boxes.insert(0, (p["cell_mm"], "#679b9f"))
            for box, color in boxes:
                a, b = (np.asarray(box).reshape(2, 2) * 10 - lo) * scale
                if np.all(b >= a):
                    draw.rectangle((*a, *b), outline=color, width=1)
            for position, color in (
                [(p["origin_mm"], "#427886"), (p["centroid_mm"], "#bf7444")]
                if p
                else []
            ):
                x, y = (np.asarray(position) * 10 - lo) * scale
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
        tiles.append((title, image))
    stack(tiles, out, min(3, len(tiles)) if axis else 1)


def pairs(doc, em):
    axis = int(doc["direction"] == "vertical")
    output = []
    for a, b in pairwise(doc["glyphs"]):
        if a["line"] != b["line"]:
            continue
        first, second = map(ink_center, (a, b))
        if first is None or second is None:
            continue
        center = second.mean(0)[axis] - first.mean(0)[axis]
        optical, tight, strips = optical_distance(first, second, axis, strip=em * 0.045)
        output.append(
            {
                "left": a["character"],
                "right": b["character"],
                "index": a["index"],
                "center_em": float(center / em),
                "optical_em": optical / em,
                "tight_em": tight / em,
                "touch_risk": bool(strips and tight < 0.34),
                "short_center": bool(center < 0.56 * em),
            }
        )
    return output


def loss(a, b):
    return float(np.mean(np.abs(np.asarray(a) - b))) if a else None


def evaluate_layout(service, obs, cfg):
    results, pair_rows = [], []
    for mode in MODES:
        for data in obs:
            if data["split"] not in {"validation", "test"}:
                continue
            direction = data["direction"]
            text = data["text"]
            pcfg = cfg | {
                "paper": "custom",
                "width": 420,
                "height": 420,
                "direction": direction,
                "layout_mode": mode,
                "glyph_engine": "phase81",
                "phrase_gap": 0,
                "letter_gap": 0.1 * cfg["size"],
            }
            _, _, docs = layout_trial(service, text, pcfg)
            doc = docs[0]
            actual = pairs(doc, cfg["size"])
            real_step = np.asarray(data["center_steps"]) * 0.79
            opt = np.asarray(data["values"])[1:, 3] * 0.79
            for row in actual:
                i = row["index"]
                row.update(
                    page=data["page"],
                    writer=data["writer"],
                    split=data["split"],
                    direction=direction,
                    mode=mode,
                    reference_centroid_em=real_step[i],
                    reference_optical_em=opt[i],
                )
            b = [a for a in actual if 0.25 < a["reference_centroid_em"] < 1.9]
            score = loss(
                [x["center_em"] for x in b], [x["reference_centroid_em"] for x in b]
            )
            optical_score = loss(
                [x["optical_em"] for x in b], [x["reference_optical_em"] for x in b]
            )
            results.append(
                {
                    "mode": mode,
                    "direction": direction,
                    "page": data["page"],
                    "writer": data["writer"],
                    "split": data["split"],
                    "paired": len(b),
                    "centroid_mae_em": score,
                    "optical_mae_em": optical_score,
                    "generated_short_centers": sum(r["short_center"] for r in actual),
                    "observed_short_centers": int((real_step < 0.56).sum()),
                    "rendered_touch_risks": sum(r["touch_risk"] for r in actual),
                }
            )
            pair_rows.extend(actual)
    return results, pair_rows


def aggregate(rows):
    result = []
    for segment in sorted({(r["split"], r["direction"], r["mode"]) for r in rows}):
        data = [
            r
            for r in rows
            if (r["split"], r["direction"], r["mode"]) == segment and r["paired"]
        ]
        n = sum(r["paired"] for r in data)
        if n:
            result.append(
                {
                    "split": segment[0],
                    "direction": segment[1],
                    "mode": segment[2],
                    "pairs": n,
                    "centroid_mae_em": sum(
                        r["paired"] * r["centroid_mae_em"] for r in data
                    )
                    / n,
                    "optical_mae_em": sum(
                        r["paired"] * r["optical_mae_em"] for r in data
                    )
                    / n,
                    "generated_short_centers": sum(
                        r["generated_short_centers"] for r in data
                    ),
                    "observed_short_centers": sum(
                        r["observed_short_centers"] for r in data
                    ),
                    "rendered_touch_risks": sum(
                        r["rendered_touch_risks"] for r in data
                    ),
                }
            )
    return result


def comparison_sources(service, text, cfg, out):
    base = cfg | {"layout_mode": "fixed", "shape_mode": "fixed", "parser": "off"}
    settings = {
        "A · Phase 8.1": {"glyph_engine": "phase81"},
        "B · KanjiVG": {"glyph_source": "reference"},
        "C · Klee One reconstruction": {"glyph_source": "klee"},
        "D · JaWildText reconstruction": {"glyph_source": "paper"},
        "E · Stroke LOD observed": {"glyph_source": "online"},
        "F · Shared component space": {"glyph_source": "shared"},
        "G · Guarded integration": {"glyph_source": "integrated"},
    }
    trials = [
        (name, sample(service, text, base | {"glyph_engine": "phase90"} | s))
        for name, s in settings.items()
    ]
    data = []
    for name, (doc, track, film) in trials:
        for slot in doc["glyphs"]:
            info = slot.get("source_study", {})
            data.append(
                {
                    "mode": name[0],
                    "character": slot["character"],
                    "index": slot["index"],
                    "source": slot["source"],
                    "requested": info.get("requested", "phase81"),
                    "sample": info.get("sample"),
                    "sequence": info.get("order"),
                    "fallback": info.get("fallback"),
                    "adjusted_components": sum(
                        c["accepted"] for c in info.get("component_space", [])
                    ),
                }
            )
    report_fig(trials, out / "source-ablation.png", scale=1.6)
    csv_write(out / "source-glyphs.csv", data)
    return trials


def candidate_gallery(root, config, out, trials):
    pattern = "木川の近くを歩く"
    bands = []
    option = config["candidate"]
    downloaded = root / option["yomogi"]
    if not downloaded.is_file():
        downloaded.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(option["yomogi_url"], timeout=25) as response:
            downloaded.write_bytes(response.read(10_000_000))
    if sha256(downloaded.read_bytes()).hexdigest() != option["yomogi_sha256"]:
        raise ValueError("Unexpected Yomogi font hash")
    for name, path in (
        ("Klee One · original font outline", root / config["study"]["klee"]),
        ("Yomogi · original font outline", downloaded),
    ):
        pic = Image.new("RGB", (690, 116), "#fffef9")
        ImageDraw.Draw(pic).text(
            (20, 18), pattern, font=ImageFont.truetype(str(path), 77), fill="#242522"
        )
        bands.append((name, pic))
    for idx in (0, 2, 3, 4):
        title, (_, track, film) = trials[idx]
        pic = raster(track, film, bounds({str(idx): trials[idx][1]}), 0.9)
        bands.append((title, pic))
    stack(bands, out / "candidates.png", 1)


def internal_metrics(slot):
    curves = curve_set(slot)
    points = np.concatenate([arc_samples(p, 60) for p in curves])
    img = Image.new("1", (120, 120))
    draw = ImageDraw.Draw(img)
    for curve in curves:
        draw.line(list(map(tuple, arc_samples(curve, 80) + 10)), fill=1, width=3)
    mask = np.asarray(img)
    occupied = binary_fill_holes(mask) & ~mask
    enclosed = int(label(occupied)[1])
    lo, hi = points.min(0), points.max(0)
    return {
        "center_x": float(points.mean(0)[0]),
        "center_y": float(points.mean(0)[1]),
        "aspect": float(np.ptp(points, axis=0)[0] / max(1, np.ptp(points, axis=0)[1])),
        "enclosed_regions_3px": enclosed,
        "enclosed_px_3px": int(occupied.sum()),
        "ink_area_px": int(mask.sum()),
        "density": float(mask.sum() / max(1, np.prod(hi - lo))),
        "horizontal_stroke_gap": parallel_gap(curves, 0),
        "vertical_stroke_gap": parallel_gap(curves, 1),
    }


def parallel_gap(curves, axis):
    eligible = []
    for curve in curves:
        sample = arc_samples(curve, 40)
        chord = sample[-1] - sample[0]
        span, cross = abs(chord[axis]), abs(chord[1 - axis])
        length = np.linalg.norm(np.diff(sample, axis=0), axis=1).sum()
        if span >= 9 and span >= max(cross * 2.15, length * 0.77):
            eligible.append(sample)
    gaps = []
    for i, a in enumerate(eligible):
        for b in eligible[i + 1 :]:
            lo = max(a[:, axis].min(), b[:, axis].min())
            hi = min(a[:, axis].max(), b[:, axis].max())
            if hi - lo > 6:
                gaps.append(abs(a.mean(0)[1 - axis] - b.mean(0)[1 - axis]))
    return float(np.median(gaps)) if gaps else None


def components(service, cfg, spec, out):
    palette = ["#467e80", "#a46245", "#74608e", "#657a4f"]
    rows, parts = [], []
    focus = spec["components"] + spec["holdout"]
    tiles = []
    for c in focus:
        variants = []
        for code, settings in (
            ("A", {"glyph_engine": "phase81"}),
            ("G", {"glyph_engine": "phase90"}),
        ):
            _, _, [doc] = layout_trial(
                service,
                c,
                cfg | settings | {"layout_mode": "fixed", "shape_mode": "fixed"},
            )
            glyph = doc["glyphs"][0]
            node = {**glyph, "strokes": glyph["local"]}
            variants.append(node)
            if not node["strokes"]:
                continue
            part_space = node.get("source_study", {}).get("component_space", [])
            base = variants[0]
            comparison = geometry(curve_set(node), curve_set(base))
            rows.append(
                {
                    "character": c,
                    "mode": code,
                    "held_out": c in spec["holdout"],
                    "role_changes": sum(item["accepted"] for item in part_space),
                    **internal_metrics(node),
                    **comparison,
                }
            )
            all_paths = [arc_samples(path, 35) for path in curve_set(node)]
            for part, idx in role_partitions(node):
                xy = np.concatenate([all_paths[i] for i in idx])
                others = [p for k, p in enumerate(all_paths) if k not in idx]
                parts.append(
                    {
                        "character": c,
                        "mode": code,
                        "part": part["name"],
                        "role": part["role"],
                        "n": len(idx),
                        "x": float(xy.mean(0)[0]),
                        "y": float(xy.mean(0)[1]),
                        "width": float(np.ptp(xy, axis=0)[0]),
                        "height": float(np.ptp(xy, axis=0)[1]),
                        "neighbor_distance": float(
                            cdist(xy, np.concatenate(others)).min()
                        )
                        if others
                        else None,
                    }
                )
        image = Image.new("RGB", (232, 125), "#fffefa")
        draw = ImageDraw.Draw(image)
        for j, node in enumerate(variants):
            x = 8 + j * 112
            draw.rectangle((x, 8, x + 105, 113), outline="#e5e7df")
            for row in node["strokes"]:
                pts = arc_samples(np.asarray(row["cubics"]), 50)
                draw.line(
                    list(map(tuple, pts + np.array([x, 9]))),
                    fill=palette[row["part"] % len(palette)],
                    width=2,
                )
            if node["strokes"]:
                q = internal_metrics(node)
                mx, my = (q["center_x"] + x, q["center_y"] + 9)
                draw.ellipse((mx - 2, my - 2, mx + 2, my + 2), fill="#a17e3c")
        tiles.append((c + "  A / G", image))
    stack(tiles[: len(spec["components"])], out / "components.png", 6)
    stack(tiles[-len(spec["holdout"]) :], out / "held-glyphs.png", 5)
    csv_write(out / "components.csv", rows)
    csv_write(out / "parts.csv", parts)


def papers(root, spec, service, cfg, out):
    source = root / "runs/phase3.0/sources"
    declared = json.loads((source / "manifest.json").read_text())["pages"]
    cases = []
    for path in sorted((root / spec["paper_cases"]).glob("*.json")):
        if path.name.split("-")[0] not in {
            *spec["layout_test"],
            *spec["paper_glyph_train"],
        }:
            continue
        raw = json.loads(path.read_text())
        if raw["high"] and not raw["label_disagreement"] and "A" in raw["methods"]:
            cases.append(raw)
    accepted = {v["id"] for v in teachers()["sources"]["paper"].values()}
    trained = [row for row in cases if row["id"] in accepted]
    held = [row for row in cases if row["page"] in spec["layout_test"]]
    error = lambda row: row["methods"]["A"]["scores"]["skeleton_chamfer_100"]
    selected = (
        [min(trained, key=error), max(held, key=error)] if trained and held else []
    )
    cards = []
    measurements = []
    for row in cases:
        m = row["methods"]
        measurements.append(
            {
                "id": row["id"],
                "character": row["character"],
                "page": row["page"],
                "used_teacher": row["id"] in accepted,
                "split": "test" if row in held else "train",
                "crop_confidence": row["quality"],
                "native_ink_distance": row["stages"]["native_graph"][
                    "ink_distance_100"
                ],
                "template_distance": error(row),
                "native_curve_distance": m.get("E", {})
                .get("scores", {})
                .get("skeleton_chamfer_100"),
            }
        )
    for record in selected:
        w, h = record["size"]
        pages = (
            ("Crop", record["layers"]["aligned"]),
            ("Template fit", record["methods"]["A"]["difference"]),
            (
                "Native E",
                record["methods"].get("E", record["methods"]["A"])["difference"],
            ),
        )
        for title, uri in pages:
            crop = Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert(
                "RGB"
            )
            crop.thumbnail((160, 160))
            canvas = Image.new("RGB", (175, 170), "#fffefa")
            canvas.paste(crop, ((175 - crop.width) // 2, (170 - crop.height) // 2))
            if title == "Crop":
                x, y = (175 - crop.width) // 2, (170 - crop.height) // 2
                # Crop remains visible at left; skeleton appears as a separate panel.
                canvas2 = canvas.copy()
                d = ImageDraw.Draw(canvas2)
                for route in record["branches"]:
                    d.line(
                        [
                            (x + u * crop.width / w, y + v * crop.height / h)
                            for u, v in route
                        ],
                        fill="#1d80a1",
                        width=1,
                    )
            cards.append((record["character"] + " · " + title, canvas))
        if title and cards:
            cards.insert(len(cards) - 2, (record["character"] + " · Skeleton", canvas2))
    stack(cards, out / "reconstruction.png", 4)
    csv_write(out / "reconstruction.csv", measurements)
    for page in spec["layout_test"]:
        chosen = next(
            p
            for p in declared[page]["polygons"]
            if p["direction"] in {"vertical", "horizontal"}
        )
        image, _ = photo_crop(source / f"{page}.jpg", chosen["polygon"])
        image.thumbnail((1200, 550))
        setup = cfg | {"direction": chosen["direction"], "paper": "A4"}
        trials = [
            (name, sample(service, chosen["text"], setup | changes))
            for name, changes in ENGINE_COMPARE
        ]
        frame = bounds({i: v for i, (_, v) in enumerate(trials)})
        outputs = [("JaWildText · " + page, image)]
        outputs.extend((name, raster(t, f, frame, 1.1)) for name, (_, t, f) in trials)
        stack(
            outputs,
            out / f"paper-{chosen['direction']}.png",
            3 if chosen["direction"] == "vertical" else 1,
        )


ENGINE_COMPARE = (
    ("A · Phase 8.1", {"glyph_engine": "phase81", "layout_mode": "bounds"}),
    ("G · Phase 9.0", {"glyph_engine": "phase90", "layout_mode": "integrated"}),
)


def documents(service, cfg, spec, documents, out):
    temporal = []
    for name, row in documents.items():
        trial = [
            (
                label,
                sample(
                    service,
                    row["text"],
                    cfg | opts | {"direction": row.get("direction", "horizontal")},
                ),
            )
            for label, opts in ENGINE_COMPARE
        ]
        report_fig(
            trial,
            out / f"{name}.png",
            scale=1.2,
            columns=2 if name in {"vertical", "memo"} else 1,
        )
        for method, (_, track, _) in trial:
            totals = {"contact": 0.0, "pen_up": 0.0}
            for event in track["events"]:
                points = event["samples"]["t_s"]
                totals[event["state"]] += points[-1] - points[0]
            temporal.append(
                {
                    "document": name,
                    "mode": method[0],
                    "draw_s": totals["contact"],
                    "air_s": totals["pen_up"],
                    "total_s": sum(totals.values()),
                }
            )
    csv_write(out / "document-rhythm.csv", temporal)
    for direction in ("horizontal", "vertical"):
        settings = cfg | {
            "direction": direction,
            "paper": "A4",
            "layout_mode": "bounds",
        }
        trial = []
        for key, mode in zip("ABCDEFG", MODES, strict=True):
            label = dict(
                zip(
                    MODES,
                    (
                        "Ink box",
                        "Fixed cell",
                        "Class width",
                        "Glyph metrics",
                        "Optical",
                        "Learned",
                        "Integrated",
                    ),
                    strict=True,
                )
            )[mode]
            trial.append(
                (
                    key + " · " + label,
                    sample(service, spec["focus"], settings | {"layout_mode": mode}),
                )
            )
        report_fig(
            trial,
            out / f"layout-{direction}.png",
            scale=1.25,
            columns=4 if direction == "vertical" else 1,
        )
        rectangles(
            [trial[i] for i in (0, 1, 6)],
            out / f"cells-{direction}.png",
            direction == "vertical",
        )
    negative_controls(service, cfg, out)
    problem_cases(service, cfg, out)
    symbols(service, cfg, out)


def symbols(service, cfg, out):
    text = "キャー（A12）。\n［小さな山］\n＋10－2％"
    for direction in ("horizontal", "vertical"):
        common = cfg | {"glyph_engine": "phase90", "direction": direction}
        variants = [
            (name, sample(service, text, common | {"layout_mode": mode}))
            for name, mode in (("Ink bounds", "bounds"), ("Integrated", "integrated"))
        ]
        rectangles(variants, out / f"symbols-{direction}.png", direction == "vertical")


def negative_controls(service, cfg, out):
    text = "ご一緒に川の近くを歩き、三日間の出来事を一人で振り返りました。"
    options = (
        ("G · Integrated", {"layout_mode": "integrated"}),
        ("Over-tight", {"layout_mode": "bounds", "letter_gap": 0, "phrase_gap": 0}),
        ("Over-fixed", {"layout_mode": "fixed", "letter_gap": 2.8, "phrase_gap": 0}),
        ("Too much jitter", {"layout_mode": "integrated", "variation": 0.24}),
    )
    trial = [(name, sample(service, text, cfg | option)) for name, option in options]
    common = cfg | {"layout_mode": "integrated"}
    mixed = {
        str(i): {"character": char, "alt": "reference"}
        for i, char in enumerate(text)
        if i % 3 == 0 and char.isalnum()
    }
    doc = trial[0][1][0]
    target = next(g for g in doc["glyphs"] if g["character"] == "近")
    first = target["local"][0]["part"]
    strokes = [
        {k: row[k] for k in ("cubics", "component", "part")}
        for row in target["local"]
        if row["part"] != first
    ]
    if strokes:
        dropped = {
            str(target["index"]): {"character": target["character"], "strokes": strokes}
        }
        trial.append(("Missing component", sample(service, text, common, dropped)))
    trial.append(("Mixed reference and hand", sample(service, text, common, mixed)))
    report_fig(trial, out / "controls.png", scale=1.35)


def problem_cases(service, cfg, out):
    text = "ご一緒\n一人\n一緒に\n三日間\n川の近く"
    common = cfg | {"direction": "vertical", "parser": "off"}
    trials = [
        (name, sample(service, text, common | {"layout_mode": mode}))
        for mode, name in (
            ("bounds", "A · ink bounds"),
            ("integrated", "G · logical cells"),
        )
    ]
    rectangles(trials, out / "vertical-regressions.png", True)
    records = []
    for name, (doc, _, _) in trials:
        for pair in pairs(doc, cfg["size"]):
            records.append({"mode": name[0], **pair})
    csv_write(out / "vertical-regressions.csv", records)


def plot_layout_summary(data, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.1), dpi=142, layout="constrained")
    for ax, direction in zip(axes, ("horizontal", "vertical"), strict=True):
        records = {
            row["mode"]: row
            for row in data
            if row["split"] == "test" and row["direction"] == direction
        }
        x = np.arange(len(MODES))
        for key, offset, caption, color in (
            ("centroid_mae_em", -0.16, "Centroid distance", "#477f85"),
            ("optical_mae_em", 0.16, "Optical clearance", "#af7250"),
        ):
            ax.bar(
                x + offset,
                [float(records[m][key]) for m in MODES],
                0.3,
                label=caption,
                color=color,
            )
        ax.set_xticks(x, list("ABCDEFG"))
        ax.set_title(direction.capitalize() + " · held-out page")
        ax.set_ylabel("Mean absolute error / em")
        ax.legend(fontsize=7.5)
    fig.savefig(out / "layout-score.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("phase90.toml"))
    parser.add_argument("--out", type=Path, default=Path("runs/phase9.0"))
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    root = opts.config.resolve().parent
    config = tomllib.loads(opts.config.read_text())
    spec = config["study"]
    service = Service(root / spec["studio"])
    cfg = {
        "glyph_engine": "phase81",
        "variation": 0,
        "size": spec["size_mm"],
        "width_mm": spec["width_mm"],
        "letter_gap": spec["size_mm"] * 0.10,
        "ruling": "none",
        "paper": "A4",
    }
    try:
        trials = comparison_sources(service, spec["source_focus"], cfg, opts.out)
        candidate_gallery(root, config, opts.out, trials)
        components(service, cfg, spec, opts.out)
        papers(root, spec, service, cfg, opts.out)
        documents(service, cfg, spec, config["documents"], opts.out)
        obs = json.loads((opts.out / "observations.json").read_text())
        results, rows = evaluate_layout(service, obs, cfg)
        csv_write(opts.out / "layout-lines.csv", results)
        csv_write(opts.out / "layout-pairs.csv", rows)
        summary = aggregate(results)
        csv_write(opts.out / "layout-summary.csv", summary)
        plot_layout_summary(summary, opts.out)
        json_write(
            opts.out / "sources-summary.json",
            {
                "inventory": {k: len(v) for k, v in teachers()["sources"].items()},
                "rejections": teachers()["rejections"],
                "roles": teachers()["roles"],
                "layout_training": {
                    k: {x: v[x] for x in ("pages", "writers", "lines", "pairs_n")}
                    for k, v in learned()["directions"].items()
                },
                "novel_classes": spec["holdout"],
                "test_documents": spec["layout_test"],
            },
        )
    finally:
        service.close()


if __name__ == "__main__":
    main()
