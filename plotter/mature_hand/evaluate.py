"""Measure spatial motion proxies independently of text legibility."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..observed_hand.corpus import normalize
from .motor import inspect, local_jerk, refine, sample_glyph, terminal_cost, turns
from .style import STYLE_WRITER, maximum_displacement, shape_distance, stroke_length

EFFORTS = (0.0, 0.65, 1.8, 5.4)


def loose_smooth(paths):
    return tuple(
        gaussian_filter1d(p, 2.2, axis=0, mode="nearest") for p in sample_glyph(paths)
    )


def measurements(a, b):
    x, y = sample_glyph(a), sample_glyph(b)
    corners = sum(
        np.count_nonzero(np.abs(turns(p[::2])) > 0.80) for p in y if len(p) > 5
    )
    endpoints = max(
        float(np.linalg.norm(q[[0, -1]] - p[[0, -1]], axis=1).max())
        for p, q in zip(x, y, strict=True)
    )
    return {
        "space_third_difference": local_jerk(y),
        "length": stroke_length(b),
        "max_displacement": maximum_displacement(x, y),
        "max_endpoint_displacement": endpoints,
        "stroke_count": len(b),
        "coarse_turns": corners,
        "pen_up_angle_cost": terminal_cost(b),
    }


def usable(record, book, split):
    return (
        record.split == split
        and record.writer in {None, STYLE_WRITER}
        and len(record.paths) == len(book.lookup(record.character).base.paths)
    )


def threshold_study(book, records):
    selected = [r for r in records if usable(r, book, "validation")]
    rows = []
    reference = {r.sample_id: sample_glyph(normalize(r.paths)) for r in selected}
    for effort in EFFORTS:
        metrics = []
        for record in selected:
            q, _ = book.shape(record.character, "habits", 0.0)
            baseline = book.lookup(record.character).size
            a = tuple(p / baseline for p in q)
            b, details = (
                refine(a, effort) if effort else (a, {"iterations": 0, "trims": 0})
            )
            values = measurements(a, b)
            metrics.append(
                values
                | {
                    "ordered_point_gap": min(
                        0.40,
                        shape_distance(sample_glyph(b), reference[record.sample_id]),
                    ),
                    "before_jerk": local_jerk(sample_glyph(a)),
                    **details,
                }
            )
        magnitude = [x["max_displacement"] for x in metrics]
        rows.append(
            {
                "effort": effort,
                "held_recordings": len(metrics),
                "ordered_medoid_gap": float(
                    np.median([x["ordered_point_gap"] for x in metrics])
                ),
                "p95_displacement": float(np.quantile(magnitude, 0.95)),
                "fraction_third_difference": float(
                    sum(x["space_third_difference"] for x in metrics)
                    / sum(x["before_jerk"] for x in metrics)
                ),
                "trims": sum(x["trims"] for x in metrics),
            }
        )
    control = rows[0]["ordered_medoid_gap"]
    accepted = [
        x
        for x in rows
        if x["p95_displacement"] <= 0.027 and x["ordered_medoid_gap"] <= control + 0.003
    ]
    return rows, min(accepted, key=lambda x: x["fraction_third_difference"])["effort"]


def held_cases(book, records, effort):
    output = []
    for s in records:
        if not usable(s, book, "test"):
            continue
        target = sample_glyph(normalize(s.paths))
        by_stage = {
            key: book.shape(s.character, key, effort)
            for key in ("raw", "base", "habits", "mature")
        }
        reference = by_stage["base"][0]
        source_size = book.lookup(s.character).size
        smooth = loose_smooth(by_stage["habits"][0])
        for stage, (paths, info) in [
            *by_stage.items(),
            ("unconstrained_blur", (smooth, {"iterations": 0, "trims": 0})),
        ]:
            metrics = measurements(reference, paths)
            q = sample_glyph([p / source_size for p in paths])
            output.append(
                {
                    "character": s.character,
                    "recording": s.sample_id,
                    "recording_source": s.source,
                    "stage": stage,
                    "mean_matched_point_error": min(0.60, shape_distance(q, target)),
                    "shared_habit_error": book.habits.mismatch(paths),
                    **metrics,
                    **info,
                }
            )
    return output


def habit_examples(book, characters, effort):
    output = []
    for c in dict.fromkeys(characters):
        original = book.lookup(c).base
        a, _ = book.shape(c, "base", effort)
        b, _ = book.shape(c, "habits", effort)
        for i, (p, q) in enumerate(zip(a, b, strict=True)):
            model = inspect(p)
            wanted = book.habits.values.get(model.kind)
            if not wanted:
                continue
            g = inspect(q)
            output.append(
                {
                    "character": c,
                    "stroke": i + 1,
                    "source": original.source,
                    "kind": model.kind,
                    "direction_before_deg": float(np.degrees(model.direction)),
                    "direction_after_deg": float(np.degrees(g.direction)),
                    "habit_reference_deg": float(np.degrees(wanted.direction)),
                    "mean_normal_error_before": float(
                        np.abs(model.frame[:, 1] - wanted.path[:, 1]).mean()
                    ),
                    "mean_normal_error_after": float(
                        np.abs(g.frame[:, 1] - wanted.path[:, 1]).mean()
                    ),
                }
            )
    return output


def group_counts(records):
    counts = defaultdict(int)
    for r in records:
        if r.writer in {None, STYLE_WRITER} and r.split in {
            "train",
            "validation",
            "test",
        }:
            counts[r.source, r.split] += 1
    return [
        {"source": s, "split": f, "recordings": n}
        for (s, f), n in sorted(counts.items())
    ]
