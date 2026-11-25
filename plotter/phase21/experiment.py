"""Reproducible repetition, letter, and parameter comparisons."""

import tomllib
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..data import read_json, write_json
from ..export import write_png
from ..geometry import arc_samples
from ..phase2.data import LETTER, settings
from ..phase2.output import Generator
from ..phase13.render import export_document, paint
from ..phase14.pipeline import (
    cumulative_metrics,
    run_mode,
    scene_from_document,
    write_motion,
)
from ..phase14.visuals import export_svg
from ..phase14.visuals import paint as paint_motion
from ..stroke_evaluate import export_csv
from ..stroke_visuals import typography
from .model import Controls, VariationEngine

CHARACTERS = "あのすりアシミト木森永感謝様御議"
LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
PRESETS = ("legacy", "precise", "natural", "relaxed", "expressive", "faithful")


def load(path, results=None):
    path = Path(path).resolve()
    obj = tomllib.loads(path.read_text(encoding="utf-8"))
    cfg = obj["experiment"]
    output = (Path(results) if results else path.parent / cfg["output"]).resolve()
    if any(
        x.parent.name == "runs"
        and x.name
        in {
            "phase1",
            "phase1.1",
            "phase1.2",
            "phase1.3",
            "phase1.4",
            "phase2",
            "ballpoint",
            "smoke",
        }
        for x in (output, *output.parents)
    ):
        raise ValueError("Phase 2.1 output must use a new folder")
    return (
        settings(path.parent / cfg["source"]),
        output,
        cfg["seed"],
        {name: Controls(**obj["presets"][name]) for name in PRESETS},
    )


def motion(engine, doc, output=None):
    gen = engine.generator
    settings = gen.plan.phase14
    scene = scene_from_document(doc, 8.0, gen.kana_hash)
    profiles = {r["glyph_index"]: r.get("motion_profile") for r in doc["glyphs"]}
    for key in ("base", "corrected"):
        for record in scene[key]:
            if profiles[record["glyph_index"]]:
                record["motion_profile"] = profiles[record["glyph_index"]]
    records, phases = run_mode(scene, settings, "gesture")
    image = paint_motion(scene, records, phases, "gesture")
    if output:
        write_png(output / "motion.png", image, {"kind": "simulated handwriting"})
        export_svg(output / "motion.svg", scene, records, phases, "gesture")
        summary = cumulative_metrics(phases, records)
        write_motion(
            output / "motion.json", scene, records, phases, "gesture", settings, summary
        )
        payload = read_json(output / "motion.json")
        payload["phase21_controls"] = doc.get("variation_controls")
        payload["glyph_motion_profiles"] = profiles
        write_json(output / "motion.json", payload)
    return image, records, phases


def export(engine, text, seed, variant, columns, folder, *, strength=None, moving=True):
    doc, curves = engine.document(text, seed, variant, columns, strength)
    export_document(folder, "uniform", doc, curves, "uniform")
    images = (paint(curves, doc["coordinate_system"]["size"]),)
    if moving:
        images += (motion(engine, doc, folder)[0],)
    return doc, images


def samples(row):
    return np.array(
        [
            arc_samples(np.asarray(s["curve_parameters"]["segments"]), 16)
            for s in row["strokes"]
        ]
    )


def distance(shapes):
    return float(
        np.mean(
            [
                np.linalg.norm(b - a, axis=-1).mean()
                for i, a in enumerate(shapes)
                for b in shapes[i + 1 :]
            ]
        )
    )


def lag(values, rows):
    pairs = [
        (a, b)
        for i, (a, b) in enumerate(zip(values, values[1:]))
        if rows[i]["line"] == rows[i + 1]["line"]
    ]
    both = np.asarray(pairs)
    if len(both) < 3 or np.min(both.std(axis=0)) < 1e-8:
        return None
    return float(np.corrcoef(both.T)[0, 1])


def measurements(doc, mean, parts):
    rows = doc["glyphs"]
    all_points = np.array([samples(r) for r in rows])
    relative = all_points - np.array([r["origin"] for r in rows])[:, None, None, :]
    reference = samples(mean["glyphs"][0]) - mean["glyphs"][0]["origin"]
    raw = relative - reference
    fixed = np.column_stack((reference.reshape(-1, 2), np.ones(reference.size // 2)))
    residuals = []
    for x in relative:
        points = x.reshape(-1, 2)
        transform = np.linalg.lstsq(
            np.column_stack((points, np.ones(len(points)))), fixed[:, :2], rcond=None
        )[0]
        residuals.append(
            (points @ transform[:2] + transform[2] - fixed[:, :2]).reshape(
                reference.shape
            )
        )
    residuals = np.array(residuals)
    components = np.array(
        [[shape[list(p[2])].mean(axis=(0, 1)) for p in parts] for shape in residuals]
    )
    stroke_centers = residuals.mean(axis=2)
    bounds = np.ptp(relative.reshape(len(rows), -1, 2), axis=1)
    gaps = [r.get("shape_gap", r["gap_from_previous"]) for r in rows]
    gaps = [x for x in gaps if x is not None]
    baseline_offsets = [
        r["origin"][1] - base["origin"][1]
        for r, base in zip(rows, mean["glyphs"], strict=True)
    ]
    return {
        "letters": len(rows),
        "shape_raw_pair_distance": distance(relative),
        "shape_affine_removed_pair_distance": distance(residuals),
        "component_centroid_pair_distance": distance(components),
        "stroke_internal_pair_distance": distance(
            residuals - stroke_centers[:, :, None, :]
        ),
        "distance_from_mean": float(np.linalg.norm(raw, axis=-1).mean()),
        "width_sd": float(bounds[:, 0].std()),
        "height_sd": float(bounds[:, 1].std()),
        "gap_sd": float(np.std(gaps)),
        "baseline_sd": float(np.std(baseline_offsets)),
        "baseline_lag1": lag(baseline_offsets, rows),
        "active": sum(r["variant_scale"] > 0 for r in rows),
        "repaired_strokes": sum(r.get("repaired_strokes", 0) for r in rows),
        "mean_retained_gain": float(np.mean([r["variant_scale"] for r in rows])),
        "issues": sum(sum(r["new_issues"].values()) for r in rows),
    }


def sheet(path, rows, title, subtitle, width=1250):
    panels = []
    for label, image in rows:
        scale = min(1.0, (width - 190) / image.width)
        resized = image.resize(
            (round(image.width * scale), round(image.height * scale)),
            Image.Resampling.LANCZOS,
        )
        panels.append((label, resized))
    canvas = Image.new(
        "RGB", (width, 78 + sum(x.height + 14 for _, x in panels)), "#eaf0f2"
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((23, 10), title, fill="#203944", font=typography(27, True))
    draw.text((23, 51), subtitle, fill="#415964", font=typography(14))
    at = 77
    for label, image in panels:
        draw.text((24, at + 13), label, fill="#263e4b", font=typography(15, True))
        canvas.paste(image, (159, at))
        at += image.height + 14
    write_png(path, canvas, {})


def plot(path, rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for method, color in (("legacy", "#9c5123"), ("new", "#137982")):
        data = [
            [r for r in rows if r["method"] == method and r["strength"] == level]
            for level in LEVELS
        ]
        for ax, field, label in (
            (
                axes[0],
                "shape_affine_removed_pair_distance",
                "位置・大きさ・傾きを除いた字形の距離",
            ),
            (axes[1], "active", "字形の変動が残った割合 (%)"),
        ):
            values = [
                np.mean(
                    [
                        r[field] if field != "active" else 100 * r[field] / r["letters"]
                        for r in group
                    ]
                )
                for group in data
            ]
            ax.plot(LEVELS, values, "o-", color=color, label=method)
            ax.set(xlabel="設定した強度", ylabel=label)
            ax.grid(alpha=0.25)
    axes[0].legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def benchmark(plan, root, seed, presets, *, section="all"):
    gen = Generator(plan)
    natural = VariationEngine(gen, presets["natural"])
    legacy = VariationEngine(gen, presets["legacy"], legacy=True)
    if section in ("all", "letters"):
        export(natural, LETTER, seed, 1, 24, root / "letter" / "baseline", strength=0.0)
        panels = []
        ink_panels = []
        for name in PRESETS:
            engine = VariationEngine(gen, presets[name], legacy=name == "legacy")
            _, images = export(engine, LETTER, seed, 1, 24, root / "letter" / name)
            panels.append((name, images[0]))
            ink_panels.append((name, images[1]))
        sheet(
            root / "letter-uniform.png",
            panels,
            "同じ礼状の書き分け",
            "同じ文章と乱数で比較。一定幅の中心線。",
        )
        sheet(
            root / "letter-motion.png",
            ink_panels,
            "運筆と筆圧を含む礼状",
            "紙面上の線幅と濃さを速度・荷重からシミュレート。",
        )
    if section in ("all", "repetition"):
        repeat(root, seed, gen, natural, legacy)
    if section in ("all", "controls"):
        parameter_samples(root, seed, gen)


def repeat(root, seed, gen, natural, legacy):
    rows = []
    corr = []
    independent = VariationEngine(gen, replace(natural.controls, correlation=0.0))
    for char in CHARACTERS:
        text = char * 30
        mean = natural.base_document(text, seed, 10)
        parts = gen.features(char)["parts"]
        panels = []
        for strength in LEVELS:
            for name, engine in (("legacy", legacy), ("new", natural)):
                doc, curves = engine.document(text, seed, 1, 10, strength)
                result = measurements(doc, mean, parts)
                rows.append(
                    {
                        "character": char,
                        "strength": strength,
                        "method": name,
                        "applied_strength": min(2.0, strength)
                        if name == "legacy"
                        else strength,
                        **result,
                    }
                )
                if name == "new" or char in "感あ":
                    panels.append(
                        (
                            f"{name}  {strength:g}",
                            paint(curves, doc["coordinate_system"]["size"]),
                        )
                    )
        sheet(
            root / "repeat" / f"U+{ord(char):04X}.png",
            panels,
            f"「{char}」を各条件で30字",
            "10字ずつの連続筆記。強度を上げても筆順と筆画数は共通。",
        )
        for name, engine in (("independent", independent), ("correlated", natural)):
            doc, _ = engine.document(text, seed, 1, 10, 1.0)
            corr.append(
                {"character": char, "method": name, **measurements(doc, mean, parts)}
            )
    export_csv(root / "repetition.csv", rows)
    export_csv(root / "correlation.csv", corr)
    plot(root / "strength.png", rows)


def parameter_samples(root, seed, gen):
    clean = Controls(
        variation=2.0,
        stroke_variation=0.0,
        component_variation=0.0,
        size_variation=0.0,
        aspect_variation=0.0,
        slant_variation=0.0,
        spacing_variation=0.0,
        baseline_variation=0.0,
        pressure_variation=0.0,
        speed_variation=0.0,
    )
    rows = []
    text = "感感感感感感感感"
    for key in (
        "reference",
        "stroke_variation",
        "component_variation",
        "size_variation",
        "aspect_variation",
        "slant_variation",
        "spacing_variation",
        "baseline_variation",
        "pressure_variation",
        "speed_variation",
        "neatness 1",
        "neatness 0",
        "correlation 0",
        "correlation 0.75",
    ):
        selected_text = text
        name, _, value = key.partition(" ")
        if name == "neatness":
            selected_text = "議" * 8
        tweaks = {} if key == "reference" else {name: float(value) if value else 2.0}
        if name == "correlation":
            tweaks.update(spacing_variation=1.5, baseline_variation=1.5)
        engine = VariationEngine(gen, replace(clean, **tweaks))
        doc, curves = engine.document(selected_text, seed, 1, 12)
        moving = key in ("reference", "pressure_variation", "speed_variation")
        image = (
            motion(engine, doc)[0]
            if moving
            else paint(curves, doc["coordinate_system"]["size"])
        )
        rows.append((key, image))
    sheet(
        root / "controls.png",
        rows,
        "パラメータを個別に調整",
        "「感」8字。整形の比較には「議」を使用。pressure / speed / reference は運筆を表示。",
    )
    shape = VariationEngine(
        gen,
        replace(
            Controls(variation=2.0),
            size_variation=0.0,
            aspect_variation=0.0,
            slant_variation=0.0,
            spacing_variation=0.0,
            baseline_variation=0.0,
        ),
    )
    full = VariationEngine(gen, Controls(variation=2.0))
    examples = []
    results = []
    for char in ("感", "あ", "シ", "森"):
        text = char * 10
        base = shape.base_document(text, seed, 12)
        for label, engine, isolated in (
            ("字形のみ", shape, True),
            ("字形・大きさ・配置", full, False),
        ):
            doc, curves = engine.document(text, seed, 1, 12, shape_only=isolated)
            examples.append((label, paint(curves, doc["coordinate_system"]["size"])))
            results.append(
                {
                    "char": char,
                    "mode": label,
                    **measurements(doc, base, gen.features(char)["parts"]),
                }
            )
    sheet(
        root / "shape-only.png",
        examples,
        "字形と配置を分けた比較",
        "感・あ・シ・森を各10字。「字形のみ」は文字全体の拡大・傾き・位置を固定。",
    )
    export_csv(root / "shape-only.csv", results)
    export_csv(root / "motion-effects.csv", motion_audit(gen, seed))
    export(full, "感" * 30, seed, 1, 10, root / "repeat" / "kan-30")


def motion_audit(generator, seed):
    rows = []
    for char in "あ感":
        for mode in ("legacy", "new"):
            engine = VariationEngine(generator, Controls(), legacy=mode == "legacy")
            text = char * 30
            doc, _ = engine.document(text, seed, 1, 10, 1.0)
            post = deepcopy(doc)
            base = engine.base_document(text, seed, 10)
            _, records, phases = motion(engine, doc)
            for stroke, record in zip(
                (s for g in post["glyphs"] for s in g["strokes"]), records, strict=True
            ):
                stroke["curve_parameters"]["segments"] = (
                    record["curve"] * 109 / 8.0
                ).tolist()
            draw = [p for p in phases if p.kind == "stroke"]
            speed = np.array([p.s[-1] / (p.time[-1] - p.time[0]) for p in draw])
            force = np.array([p.force.mean() for p in draw])
            rows.append(
                {
                    "character": char,
                    "method": mode,
                    "shape_before": measurements(
                        doc, base, generator.features(char)["parts"]
                    )["shape_affine_removed_pair_distance"],
                    "shape_after": measurements(
                        post, base, generator.features(char)["parts"]
                    )["shape_affine_removed_pair_distance"],
                    "mean_pen_force_n": float(force.mean()),
                    "stroke_force_sd_n": float(force.std()),
                    "stroke_speed_sd_mm_s": float(speed.std()),
                    "speed_force_corr": float(np.corrcoef(speed, force)[0, 1]),
                }
            )
    return rows
