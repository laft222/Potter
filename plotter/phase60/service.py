"""Plan a page and derive every safety and replay result from the serialized file."""

import hashlib
import json
from collections import defaultdict

import numpy as np

from ..phase14.geometry import distance_to_segment
from .compiler import compile_motion
from .verify import summarize, validate


def trajectory_errors(timeline, ideal, cfg, check):
    paths = defaultdict(list)
    for row in timeline:
        if row["mode"] in {"lower", "draw"}:
            paths[row["stroke"]].append(
                np.asarray(row["to"][:2]) + cfg.tip_offset_mm[:2]
            )
    if len(paths) != len(ideal):
        return {
            "reconstructed_contacts": len(paths),
            "reparsed_max_xy_error_mm": None,
            "reparsed_endpoint_error_mm": None,
            "reparsed_reverse_error_mm": None,
        }

    def error(a, b):
        # Batch long pen-down paths to keep the distance matrix bounded.
        largest = 0.0
        for start in range(0, len(a), 128):
            for left in range(0, len(b) - 1, 256):
                check()
                points = a[start : start + 128, None, :]
                if left == 0:
                    nearest = np.full(len(points), np.inf)
                distances = distance_to_segment(
                    points,
                    b[None, left : min(len(b) - 1, left + 256)],
                    b[None, left + 1 : left + 257],
                )
                nearest = np.minimum(nearest, distances.min(axis=1))
            largest = max(largest, float(nearest.max()))
        return largest

    forward = reverse = endpoints = 0.0
    for j, samples in enumerate(ideal, 1):
        check()
        source = np.asarray(samples)[:, 1:3]
        decoded = np.asarray(paths[j])
        midpoint = (decoded[:-1] + decoded[1:]) * 0.5
        forward = max(forward, error(source, decoded))
        reverse = max(reverse, error(np.concatenate((decoded, midpoint)), source))
        endpoints = max(
            endpoints,
            float(np.linalg.norm(source[[0, -1]] - decoded[[0, -1]], axis=1).max()),
        )
    return {
        "reconstructed_contacts": len(paths),
        "reparsed_max_xy_error_mm": forward,
        "reparsed_endpoint_error_mm": endpoints,
        "reparsed_reverse_error_mm": reverse,
    }


def plan(track, cfg, mode, check=lambda: None):
    gcode, diagnostics = compile_motion(track, cfg, mode, check)
    parsed = validate(gcode, cfg, check)
    comparison = trajectory_errors(parsed["timeline"], diagnostics["ideal"], cfg, check)
    if parsed["simulation_ok"] and (
        comparison["reconstructed_contacts"] != diagnostics["contacts"]
        or comparison["reparsed_endpoint_error_mm"] > 0.00003
        or comparison["reparsed_max_xy_error_mm"] > cfg.chord_mm + 0.00003
        or comparison["reparsed_reverse_error_mm"] > cfg.chord_mm + 0.00003
    ):
        parsed["simulation_ok"] = False
        parsed["timeline"] = []
        parsed["errors"].append(
            {
                "code": "geometry-roundtrip",
                "line": 0,
                "message": "G-codeを再読込した軌跡が入力の許容誤差を超えました。",
            }
        )
    stats = summarize(parsed, cfg)
    return {
        "schema": "potter-a1-plan/1",
        "provenance": "virtual simulation",
        "mode": mode,
        "input_motion_sha256": track.get("motion_sha256"),
        "gcode_sha256": hashlib.sha256(gcode.encode()).hexdigest(),
        "gcode": gcode if parsed["simulation_ok"] else None,
        "verification": parsed,
        "stats": stats,
        **diagnostics,
        **comparison,
    }


def manifest(jobs, cfg):
    return {
        "schema": "potter-a1-page-jobs/1",
        "simulation_only": True,
        "profile": cfg.data(),
        "page_setup": "one file per page; same configured start state and paper registration",
        "pages": [
            {
                "page": j["page"],
                "file": j["filename"] if j["gcode"] else None,
                "sha256": j["gcode_sha256"] if j["gcode"] else None,
                "verified": j["verification"]["simulation_ok"],
                "stats": j["stats"],
            }
            for j in jobs
        ],
    }


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
