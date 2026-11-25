"""Reuse Phase 1.3 lettering and export the five motion ablations."""
from collections import defaultdict
from dataclasses import asdict

import numpy as np

from ..data import digest, write_json
from ..geometry import CELL
from ..phase13.letter import compose
from ..phase13.render import INK_WIDTH
from .geometry import adjust_glyph, infer_gesture
from .motion import simulate

MODES = ("phase13", "speed", "pressure", "gesture", "a1")
MODE_LABELS = ("Phase 1.3", "速度", "速度と筆圧", "軌跡補正と肉付け", "A1 mini 制約")


def letter_scene(model, glyphs, text, em, seed, variant, strength, *, columns=24):
    source, _ = compose(text, glyphs, model, model["hash"], seed, variant, strength, columns)
    return scene_from_document(source, em, model["hash"], text=text)


def scene_from_document(source, em, phase13_hash, *, text=None):
    scale = em/CELL
    elements = []
    corrected = []
    outline_factors = []
    last = None
    for row in source["glyphs"]:
        source_curves = [np.asarray(stroke["curve_parameters"]["segments"])*scale for stroke in row["strokes"]]
        actions = [infer_gesture(curve, em) for curve in source_curves]
        gaps = []
        for curve in source_curves:
            gaps.append(float(np.linalg.norm(curve[0, 0]-last)) if last is not None else 0.)
            last = curve[-1, -1]
        origin = np.asarray(row["origin"])*scale
        adjusted, factor = adjust_glyph(source_curves, actions, scale, origin, gaps)
        outline_factors.append(factor)
        for i, (curve, after, action) in enumerate(zip(source_curves, adjusted, actions, strict=True)):
            tag = {"glyph_index": row["glyph_index"], "character": row["character"],
                   "stroke_order": i+1, "stroke_id": row["strokes"][i]["stroke_id"], "gesture": action}
            elements.append({"curve": curve, **tag})
            corrected.append({"curve": after, **tag})
    return {
        "text": source["text"] if text is None else text,
        "seed": source["seed"], "variant": source["variant"], "strength": source["strength"],
        "em_mm": em, "size_mm": [value * scale for value in source["coordinate_system"]["size"]],
        "source": source["source"], "writer": source["writer_provenance"], "phase13_sha256": phase13_hash,
        **({"kanji_model_sha256": source["model_sha256"]} if source["kind"] == "mixed-script-stroke-document" else {}),
        "geometry_factors": outline_factors, "source_document": source,
        "base": elements, "corrected": corrected,
    }


def tuned_model(path, source_model):
    return {**source_model, "hash": digest(path)}


def run_mode(scene, settings, mode, machine=None):
    paths = scene["corrected"] if mode in {"gesture", "a1"} else scene["base"]
    if mode == "phase13":
        return paths, []
    limits = (machine or settings.machine) if mode == "a1" else None
    phases = simulate(paths, settings.human, settings.pen, limits, speed_only=mode == "speed")
    if mode == "speed":
        for phase in phases:
            phase.width = np.where(phase.contact, INK_WIDTH*scene["em_mm"]/CELL, 0.)
    return paths, phases


def cumulative_metrics(phases, records, machine=None, pen=None):
    if not phases:
        return {"seconds": None, "pen_strokes": len(records)}
    writing = [p for p in phases if p.kind == "stroke"]
    by_phase = defaultdict(float)
    for p in phases:
        by_phase[p.kind] += float(p.time[-1]-p.time[0])
    waits = [p for p in phases if p.kind=="travel"]
    lift_ink = sum(np.sum(np.linalg.norm(np.diff(p.xy, axis=0), axis=1) *
                           (p.contact[:-1] | p.contact[1:])) for p in waits)
    total = float(phases[-1].time[-1])
    summary = {
        "seconds": total, "drawing_s": by_phase["stroke"], "travel_s": by_phase["travel"],
        "z_transitions_s": by_phase["lift"]+by_phase["approach"], "dwell_s": by_phase["dwell"],
        "pen_strokes": len(records),
        "path_mm": sum(p.s[-1] for p in writing),
        "avg_draw_speed_mm_s": sum(p.s[-1] for p in writing)/by_phase["stroke"],
        "peak_draw_speed_mm_s": float(max(p.xy_speed.max() for p in writing)),
        "peak_air_speed_mm_s": float(max((p.xy_speed.max() for p in waits), default=0.)),
        "peak_draw_accel_mm_s2": float(max(p.xy_acceleration.max() for p in writing)),
        "peak_xy_accel_mm_s2": float(max(p.xy_acceleration.max() for p in phases)),
        "peak_z_speed_mm_s": float(max(max(abs(p.z_speed)) for p in phases)),
        "peak_z_accel_mm_s2": float(max(max(abs(p.z_acceleration)) for p in phases)),
        "minimum_block_ms": 1000*min(p.info["min_block_time_s"] for p in writing),
        "max_sampled_chord_error_bound_mm": max(p.info["sampled_chord_error_bound_mm"] for p in writing),
        "max_block_mm": max(p.info["max_block_length_mm"] for p in writing),
        "peak_block_mean_acceleration_mm_s2": max(p.info["max_block_mean_acceleration_mm_s2"] for p in writing),
        "peak_junction_delta_mm_s": max(p.info["peak_junction_delta_mm_s"] for p in writing),
        "zero_force_drawing_fraction": float(np.mean(np.concatenate([~p.contact for p in writing]))),
        "travel_contact_mm": float(lift_ink),
        "strokes_retimed_by_z": sum(p.info["z_sync_time_factor"] > 1.000001 for p in writing),
    }
    f = [p for p in writing if p.force is not None]
    if f:
        force_error = np.concatenate([p.force-p.target_force for p in f])
        summary["force_rmse_n"] = float(np.sqrt(np.mean(force_error**2)))
        summary["peak_force_n"] = float(max(p.force.max() for p in f))
    if machine is not None:
        summary["peak_lateral_drag_deflection_proxy_mm"] = (
            summary["peak_force_n"] * pen.coefficient_of_friction * machine.holder_lateral_compliance_mm_per_n)
        xy = np.concatenate([p.xy for p in phases])
        footprint = np.ptp(xy, axis=0)
        useable = np.array([machine.work_area_x_mm, machine.work_area_y_mm]) - 2*machine.edge_reserve_mm
        summary.update({"xy_footprint_mm": footprint.tolist(), "assumed_usable_xy_mm": useable.tolist(),
                        "fits_assumed_xy_area": bool(np.all(footprint <= useable))})
    return summary


def tail_statistics(phases):
    grouped = defaultdict(list)
    for p in phases:
        if p.kind == "stroke":
            grouped[p.info["ending"]].append(p)
    return {key: {
        "count": len(group),
        "mean_last_10_percent_speed_mm_s": float(np.mean([p.xy_speed[p.s >= .90*p.s[-1]].mean() for p in group])),
        "mean_exit_speed_mm_s": float(np.mean([p.xy_speed[-1] for p in group])),
        "mean_exit_force_n": float(np.mean([p.force[-1] for p in group])) if group[0].force is not None else None,
    } for key, group in sorted(grouped.items())}


def array_values(values):
    return None if values is None else np.asarray(values).round(8).tolist()


def pack_phase(p, pen, machine):
    force = p.force
    return {
        "phase": p.kind, "glyph_index": p.owner, "stroke_index": p.stroke_index,
        "time_s": array_values(p.time), "xy_mm": array_values(p.xy),
        "z_command_mm": array_values(p.z), "z_predicted_mm": array_values(p.actual_z),
        "xy_speed_mm_s": array_values(p.xy_speed), "xy_acceleration_mm_s2": array_values(p.xy_acceleration),
        "z_speed_mm_s": array_values(p.z_speed), "z_acceleration_mm_s2": array_values(p.z_acceleration),
        "distance_mm": array_values(p.s), "curve_curvature_rad_per_mm": array_values(p.curvature),
        "xy_tangent_acceleration_mm_s2": array_values(p.tangential_acceleration),
        "desired_xy_speed_mm_s": array_values(p.desired_speed),
        "target_force_n": array_values(p.target_force) if force is not None else None,
        "pen_force_n": array_values(force),
        "pen_pressure_normalized": array_values(force/pen.reference_force_n) if force is not None else None,
        "ink_width_mm": array_values(p.width), "ink_deposition_normalized": array_values(p.ink),
        "lateral_drag_estimate_n": array_values(pen.coefficient_of_friction*force) if force is not None else None,
        "lateral_offset_proxy_mm": array_values(pen.coefficient_of_friction*force*machine.holder_lateral_compliance_mm_per_n)
        if machine is not None and force is not None else None,
        "contact": p.contact.tolist(), "diagnostic": p.info,
    }


def glyph_times(phases, source):
    durations = defaultdict(lambda: defaultdict(float))
    for p in phases:
        durations[p.owner][p.kind] += float(p.time[-1]-p.time[0])
    return [{"glyph_index": g["glyph_index"], "character": g["character"],
             "seconds": sum(durations[g["glyph_index"]].values()) if phases else None,
             "phase_seconds": dict(durations[g["glyph_index"]])}
            for g in source["glyphs"]]


def write_motion(path, scene, records, phases, mode, settings, summary):
    result = {key: scene[key] for key in ("text", "seed", "variant", "strength", "em_mm",
                                             "size_mm", "writer", "source", "phase13_sha256")}
    if "kanji_model_sha256" in scene:
        result["kanji_model_sha256"] = scene["kanji_model_sha256"]
    pen = settings.pen
    machine = settings.machine if mode=="a1" else None
    result.update({
        "kind": "timed-kana-pen-strokes", "version": 1, "mode": mode,
        "coordinates": {"unit": "mm", "surface_z": 0, "xy_origin": "page_top_left", "z_positive": "above_paper"},
        "provenance": "simulated" if phases else "phase13_static_shape",
        "pressure_is_measured": False,
        "pen": {"shape": "round_ball", **asdict(pen)}, "human_settings": asdict(settings.human),
        "machine_settings": asdict(machine) if machine else None,
        "stats": summary, "geometry_adjustment_factors": scene["geometry_factors"] if mode in ("gesture", "a1") else None,
        "glyphs": glyph_times(phases, scene["source_document"]),
        "strokes": [{"stroke_index": index, **{k: item[k] for k in ("glyph_index", "character", "stroke_order", "stroke_id")},
                     "action": asdict(item["gesture"]), "bezier_segments_mm": item["curve"].round(8).tolist()}
                    for index, item in enumerate(records)],
        "timeline": [pack_phase(p, pen, machine) for p in phases],
    })
    write_json(path, result)
