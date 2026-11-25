"""Compare real consecutive manuscript regions with the existing document layout."""

from collections import defaultdict
from itertools import pairwise

import numpy as np

from ..phase25.common import bounds
from ..phase25.layout import optical_distance
from ..phase27 import layout
from ..phase27.service import grid
from ..phase27.shape import centered
from .metrics import describe, errors, sample
from .visuals import manuscript


def grouped_pages(rows):
    pages = defaultdict(list)
    for row in rows:
        pages[row["writer"], row["source_page"]].append(row)
    return pages


def orientation(rows):
    if "direction" in rows[0]:
        return rows[0]["direction"]
    shifts = [
        np.abs(np.asarray(b["ink_box"]).mean(0) - np.asarray(a["ink_box"]).mean(0))
        for a, b in pairwise(sorted(rows, key=lambda r: r["index"]))
        if a["line"] == b["line"] and b["index"] == a["index"] + 1
    ]
    return (
        "vertical" if shifts and np.argmax(np.median(shifts, axis=0)) else "horizontal"
    )


def runs(rows):
    run = []
    for row in sorted(rows, key=lambda r: r["index"]):
        if run and (
            run[-1]["line"] != row["line"] or run[-1]["index"] + 1 != row["index"]
        ):
            if len(run) >= 2:
                yield run
            run = []
        run.append(row)
    if len(run) >= 2:
        yield run


def spacing(a, b, axis):
    gap, _, sections = optical_distance(a, b, axis)
    return {
        "optical_gap": float(gap) if sections >= 3 else None,
        "bbox_gap": float(b[:, axis].min() - a[:, axis].max()),
        "center_step": float(bounds(b).mean(0)[axis] - bounds(a).mean(0)[axis]),
        "cross_offset": float(
            bounds(b).mean(0)[1 - axis] - bounds(a).mean(0)[1 - axis]
        ),
    }


def render_line(engine, charts, rows, direction, model, method):
    writer = (
        rows[0]["writer"]
        if rows[0]["writer"] in engine.model["writer_pose"]["all"]
        else None
    )
    entries = [(r["character"], 0, i) for i, r in enumerate(rows)]
    shapes = [centered(engine.trial(c, method, writer)[0]) for c, _, _ in entries]
    positioned = {
        "grid": grid(shapes, entries, direction),
        "learned": layout.place(
            shapes, entries, charts, model, engine.diagnostic.spec["seed"], 0, direction
        )[0],
    }
    return shapes, positioned


def paragraphs(engine, queries):
    gen = engine.gen
    charts = {
        c: layout.metrics([s.cubics for s in gen.glyphs[c].strokes])
        for c in {r["character"] for r in queries}
    }
    population = [
        obs
        for rows in grouped_pages(engine.population).values()
        if (obs := layout.observations(rows, gen, orientation(rows))) is not None
    ]
    shared = layout.fit_layout(population)
    support = defaultdict(lambda: {"glyphs": [], "gaps": []})
    for (writer, _), rows in grouped_pages(engine.support).items():
        own = layout.observations(rows, gen, orientation(rows))
        if own:
            for key in ("glyphs", "gaps"):
                support[writer][key].extend(own[key])
    personal = {
        w: layout.learn_writer_layout(rows, shared) for w, rows in support.items()
    }
    result = []
    examples = {}
    for (writer, page), rows in grouped_pages(queries).items():
        direction = orientation(rows)
        axis = int(direction == "vertical")
        em = float(np.median([np.ptp(r["ink_box"], axis=0)[1] for r in rows]))
        for line in runs(rows):
            original = [np.asarray(r["page_ink_skeleton"]) * 80 / em for r in line]
            rendered = {}
            for method in ("hierarchical", "repaired"):
                local, layouts = render_line(
                    engine,
                    charts,
                    line,
                    direction,
                    personal.get(writer, shared),
                    method,
                )
                for name, positions in layouts.items():
                    method_name = method + "_" + name
                    shapes = [sample(p) for p in positions]
                    rendered[method_name] = [
                        np.asarray(p).round(3).tolist()
                        for group in shapes
                        for p in group
                    ]
                    before = [describe(sample(p)) for p in local]
                    after = [describe(p) for p in shapes]
                    for i, (a, b) in enumerate(pairwise(shapes)):
                        truth = spacing(original[i], original[i + 1], axis)
                        generated = spacing(np.concatenate(a), np.concatenate(b), axis)
                        shape = errors(after[i + 1], before[i + 1])
                        result.append(
                            {
                                "writer": writer,
                                "page": page,
                                "direction": direction,
                                "left": line[i]["sample"],
                                "right": line[i + 1]["sample"],
                                "text": line[i]["character"] + line[i + 1]["character"],
                                "stage": method_name,
                                **{"target_" + k: v for k, v in truth.items()},
                                **{"actual_" + k: v for k, v in generated.items()},
                                **{
                                    k + "_error": abs(v - truth[k])
                                    if v is not None and truth[k] is not None
                                    else None
                                    for k, v in generated.items()
                                },
                                "layout_shape_change": shape["chamfer"],
                                "layout_aspect_change": shape["aspect_error"],
                            }
                        )
            if len(line) > examples.get(direction, {}).get("length", 0):
                boxes = np.array([r["box"] for r in line]).reshape(-1, 2, 2)
                box = [*boxes[:, 0].min(0), *boxes[:, 1].max(0)]
                examples[direction] = {
                    "text": "".join(r["character"] for r in line),
                    "length": len(line),
                    "writer": writer,
                    "page": page,
                    "direction": direction,
                    "manuscript": manuscript(
                        engine.diagnostic, page, list(map(int, box))
                    ),
                    "stages": rendered,
                }
    return result, list(examples.values())
