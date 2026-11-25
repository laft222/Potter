"""Run the linked kana, letter-size, and holder-sensitivity experiments."""
from collections import Counter
from dataclasses import replace

import numpy as np

from ..data import write_json
from ..export import write_png
from ..stroke_evaluate import export_csv
from .pipeline import (
    MODE_LABELS,
    MODES,
    cumulative_metrics,
    letter_scene,
    run_mode,
    tail_statistics,
    write_motion,
)
from .visuals import (
    atlas,
    comparison_sheet,
    export_svg,
    paint,
    profiles_plot,
    realtime,
    speed_map,
    z_plot,
)

FOCUS = "いしノトずつり"
LETTER = ("いつもおちからぞえをいただき\n"
          "ありがとうございます\n"
          "こころよりおれいもうしあげます")


def scene_at(settings, model, glyphs, text, em, columns=24):
    return letter_scene(model, glyphs, text, em, settings.seed, settings.variant, settings.strength, columns=columns)


def simulate_set(output, settings, scene, *, comparisons=True):
    scenarios, images = {}, []
    for mode, label in zip(MODES, MODE_LABELS, strict=True):
        paths, phases = run_mode(scene, settings, mode)
        metrics = cumulative_metrics(phases, paths, settings.machine if mode=="a1" else None, settings.pen)
        if mode == "a1":
            assert_machine_bounds(metrics, settings.machine)
        image = paint(scene, paths, phases, mode)
        write_png(output / f"{mode}.png", image, {"mode": mode, "size_mm": scene["em_mm"]})
        export_svg(output / f"{mode}.svg", scene, paths, phases, mode)
        write_motion(output / f"{mode}.json", scene, paths, phases, mode, settings, metrics)
        scenarios[mode] = paths, phases, metrics
        if comparisons:
            images.append((label, image))
    if comparisons:
        comparison_sheet(output / "comparison.png", images, f"方式別の筆記  {scene['em_mm']:g} mm",
                         "同じ文字・文字枠・配置で比較。Phase 1.3 と速度のみは同じ線幅・軌跡。")
    return scenarios


def test_holder(curves, settings, em):
    options = {
        "default": {},
        "slow_holder": {"holder_delay_s": .040, "holder_resonance_hz": 18., "holder_damping_ratio": .57},
        "paper_plus_0_12_mm": {"z_surface_offset_mm": -.12},
        "paper_minus_0_12_mm": {"z_surface_offset_mm": .12},
        "softer_spring": {"holder_stiffness_n_per_mm": 1.40},
        "lower_xy_acceleration": {"xy_acceleration_mm_s2": 250.},
        "faster_z": {"z_speed_mm_s": 12., "z_acceleration_mm_s2": 350.},
        "passive_spring": {"z_force_tracking": 0.},
    }
    results = []
    for name, patch in options.items():
        machine = replace(settings.machine, **patch)
        records, phases = run_mode(curves, settings, "a1", machine=machine)
        metrics = cumulative_metrics(phases, records, machine, settings.pen)
        results.append({"scenario": name, "em_mm": em, **patch, **metrics})
    return results


def preview_experiment(output, model, glyphs, settings):
    author_sizes = []
    saved = {}
    artifacts = {}
    for em in settings.sizes:
        tag = f"{em:g}mm"
        for name, text in (("focus", FOCUS), ("letter", LETTER)):
            scene = scene_at(settings, model, glyphs, text, em)
            folder = output / name / tag
            scenarios = simulate_set(folder, settings, scene)
            saved[name, em] = scene, scenarios
            author_sizes.extend({"sample": name, "em_mm": em, "mode": k, **data[2]}
                                for k, data in scenarios.items())
    em = settings.default_size
    for name in ("focus", "letter"):
        scene, scenarios = saved[name, em]
        folder = output / name / f"{em:g}mm"
        for mode in ("gesture", "a1"):
            records, phases, _ = scenarios[mode]
            speed_map(folder / f"{mode}-speed.png", scene, records, phases, mode)
            file = folder / f"{mode}-realtime.mp4"
            meta = realtime(file, scene, phases, mode, settings.fps)
            artifacts[str(file.relative_to(output))] = meta
    focus, scenarios = saved["focus", em]
    records, ideal, _ = scenarios["gesture"]
    _, machine, _ = scenarios["a1"]
    profiles_plot(output / "profiles.png", records, ideal, machine)
    z_plot(output / "xy-z-contact.png", records, machine)
    acts = Counter(p.info["ending"] for p in ideal if p.kind=="stroke")
    letter_at_size = [(f"{size:g} mm", paint(saved["letter", size][0],
                                             *saved["letter", size][1]["gesture"][:2], "gesture", 10.))
                      for size in settings.sizes]
    comparison_sheet(output / "letter-sizes.png", letter_at_size, "文字サイズの比較",
                     "同じ文章とボール径。各行は同じ縮尺。")
    sensitivity = test_holder(focus, settings, em)
    export_csv(output / "holder-sensitivity.csv", sensitivity)
    export_csv(output / "document-times.csv", author_sizes)
    kana_counts = all_kana(output, model, glyphs, settings)
    write_json(output / "experiment.json", {
        "scope": "simulation", "sizes_mm": list(settings.sizes), "default_size_mm": em,
        "focus_gestures": dict(acts), "focus_tails_human": tail_statistics(ideal),
        "focus_tails_a1": tail_statistics(machine), "timings": author_sizes, "animations": artifacts,
        "kana": kana_counts, "holder_sensitivity": sensitivity,
    })


def assert_machine_bounds(metrics, machine):
    errors = {
        "XY travel speed": metrics["peak_air_speed_mm_s"] - machine.xy_travel_speed_mm_s,
        "XY drawing speed": metrics["peak_draw_speed_mm_s"] - max(machine.xy_draw_speed_mm_s,
                                                                 machine.xy_flourish_speed_mm_s),
        "XY acceleration": metrics["peak_xy_accel_mm_s2"] - machine.xy_acceleration_mm_s2,
        "average block acceleration": metrics["peak_block_mean_acceleration_mm_s2"] - machine.xy_acceleration_mm_s2,
        "junction change": metrics["peak_junction_delta_mm_s"] - machine.junction_delta_mm_s,
        "Z speed": metrics["peak_z_speed_mm_s"] - machine.z_speed_mm_s,
        "Z acceleration": metrics["peak_z_accel_mm_s2"] - machine.z_acceleration_mm_s2,
        "chord tolerance": metrics["max_sampled_chord_error_bound_mm"] - machine.chord_tolerance_mm,
        "max segment": metrics["max_block_mm"] - machine.max_segment_mm,
        "min block time": machine.min_segment_s - metrics["minimum_block_ms"]/1000,
    }
    invalid = {k: v for k, v in errors.items() if v > 1e-6}
    if invalid:
        raise ValueError(f"Simulated machine limits exceeded: {invalid}")


def all_kana(output, model, glyphs, settings):
    em = settings.default_size
    images, times, factors = [], [], []
    for char in model["characters"]:
        for size in settings.sizes:
            scene = scene_at(settings, model, glyphs, char, size)
            before, human, motion_stats = None, None, None
            for mode in ("phase13", "speed", "pressure", "gesture", "a1"):
                if mode=="pressure":
                    # Timing is intentionally shared with the speed-only ablation.
                    metrics = motion_stats
                else:
                    records, phases = run_mode(scene, settings, mode)
                    metrics = cumulative_metrics(phases, records, settings.machine if mode=="a1" else None,
                                                 settings.pen)
                if mode=="a1":
                    assert_machine_bounds(metrics, settings.machine)
                if mode=="speed":
                    motion_stats = metrics.copy()
                if size==em and mode=="phase13":
                    before = paint(scene, scene["corrected"], [], mode, scale=11.)
                if size==em and mode=="gesture":
                    human = paint(scene, records, phases, mode, scale=11.)
                if size==em and mode=="gesture":
                    factors.extend(scene["geometry_factors"])
                times.append({"character": char, "unicode_hex": f"{ord(char):04X}",
                              "em_mm": size, "mode": mode, "seconds": metrics["seconds"],
                              "drawing_seconds": metrics.get("drawing_s"),
                              "pen_strokes": metrics["pen_strokes"],
                              "peak_draw_speed_mm_s": metrics.get("peak_draw_speed_mm_s"),
                              "peak_xy_accel_mm_s2": metrics.get("peak_xy_accel_mm_s2")})
            if size == em:
                images.append((char, before, human))
    atlas(output / "all-kana-before-after.png", images, em)
    export_csv(output / "kana-times.csv", times)
    return {
        "characters": len(images), "correction_full": sum(x==1 for x in factors),
        "correction_attenuated": sum(0 < x < 1 for x in factors),
        "correction_skipped": sum(x==0 for x in factors), "aggregates": {
            f"{s:g}mm": {m: {
                "mean_seconds": float(np.mean([r["seconds"] for r in times if r["em_mm"]==s and r["mode"]==m])),
                "max_xy_accel_mm_s2": max(r["peak_xy_accel_mm_s2"] for r in times if r["mode"]==m and r["em_mm"]==s),
            } for m in ("gesture","a1")} for s in settings.sizes
        },
    }
