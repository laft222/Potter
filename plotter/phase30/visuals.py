"""Render evaluated crops and stage geometry for the local studio and report."""

from base64 import b64decode, b64encode
from io import BytesIO

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from ..data import atomic_bytes
from ..phase28.model import paths_of
from .engine import TRIALS
from .metrics import sample


def manuscript(study, page, box):
    path = study.out / "pages" / page / "working.png"
    with Image.open(path) as image:
        crop = image.crop(box).convert("RGB")
        crop.thumbnail((640, 640))
        buffer = BytesIO()
        crop.save(buffer, "PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def points(strokes):
    return [np.asarray(stroke).round(3).tolist() for stroke in strokes]


def case_data(engine, row, glyph_stats, part_stats, donors):
    char, writer = row["character"], row["writer"]
    owner = writer if writer in engine.model["writer_pose"]["all"] else None
    tree = engine.structure(char)
    stages = {
        "reference": points(sample(paths_of(row, "reference"))),
        "estimated": points(sample(paths_of(row, "curves"))),
        "refit": points(sample(paths_of(row))),
    }
    parts = {}
    for name in TRIALS:
        curves, note = engine.trial(char, name, owner)
        stages[name] = points(sample(curves))
        if name == "pre_repair":
            for i, node in enumerate(tree["nodes"]):
                route = note["routes"].get(node.key, {})
                parts[node.key] = {
                    "box": note["planned_boxes"][i],
                    "route": route.get("route"),
                }
                if "native_points" in route:
                    parts[node.key].update(
                        {
                            "sample": route["sample"],
                            "writer": route["writer"],
                            "character": route["character"],
                            "different_characters": route["writer_distinct_characters"],
                            "donor": points(
                                donors[route["sample"], route["source_node"]]
                            ),
                            "aggregated": points(route["native_points"]),
                            "placed": points(route["placed_points"]),
                        }
                    )
    nodes = [
        {
            "key": n.key,
            "element": n.element,
            "role": tree["roles"][i],
            "strokes": list(n.indexes),
        }
        for i, n in enumerate(tree["nodes"])
        if n.kind == "component" and n.element
    ]
    first = glyph_stats[row["sample"], "reference"]
    return {
        "sample": row["sample"],
        "character": char,
        "writer": writer,
        "fold": first["fold"],
        "character_status": first["character_status"],
        "elements": sorted({n["element"] for n in nodes}),
        "source_page": row["source_page"],
        "license": row["license"],
        "manuscript": manuscript(engine.diagnostic, row["source_page"], row["box"]),
        "skeleton": np.asarray(row["ink_skeleton"]).round(3).tolist(),
        "nodes": nodes,
        "parts": parts,
        "stages": stages,
        "glyph_metrics": [glyph_stats[row["sample"], name] for name in stages],
        "component_metrics": part_stats,
    }


def draw_paths(ax, paths, box=None):
    for stroke in paths:
        x, y = np.asarray(stroke).T
        ax.plot(x, y, color="#17292e", solid_capstyle="round", linewidth=1.4)
    if box is not None:
        x, y = box[0]
        w, h = np.asarray(box[1]) - box[0]
        ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=0.8, edgecolor="#117d83"))
    ax.invert_yaxis()
    ax.set_aspect("equal")


def source_image(uri):
    with Image.open(BytesIO(b64decode(uri.split(",", 1)[1]))) as img:
        return np.array(img)


def save_png(study, figure, name):
    data = BytesIO()
    figure.savefig(
        data,
        format="png",
        dpi=145,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Software": "plotter Phase 3.0"},
    )
    atomic_bytes(study.out / "examples" / name, data.getvalue())
    plt.close(figure)


def gallery(study, cases, paragraphs, component_cases):
    names = (
        "estimated",
        "refit",
        "hierarchical",
        "pre_repair",
        "repaired",
        "isotropic",
    )
    fig, axes = plt.subplots(
        len(cases),
        len(names) + 1,
        squeeze=False,
        figsize=(15, 2.8 * len(cases)),
        layout="constrained",
    )
    for row, case in zip(axes, cases, strict=True):
        row[0].imshow(source_image(case["manuscript"]))
        row[0].set_title(case["sample"], fontsize=9)
        for ax, name in zip(row[1:], names, strict=True):
            box = case["parts"]["root"]["box"] if name == "pre_repair" else None
            draw_paths(ax, case["stages"][name], box)
            ax.set(xlim=(0, 109), ylim=(109, 0), title=name.replace("_", " "))
        for ax in row:
            ax.axis("off")
    fig.suptitle(
        "JaWildText (Apache-2.0) | Closest and furthest repaired results relative to the baseline"
    )
    save_png(study, fig, "stage-comparison.png")
    donors = [
        (case, key, info)
        for case in component_cases
        for key, info in case["parts"].items()
        if "donor" in info and any(n["key"] == key for n in case["nodes"])
    ]
    if donors:
        case, key, part = max(donors, key=lambda x: len(x[2]["donor"]))
        node = next(n for n in case["nodes"] if n["key"] == key)
        fig, axes = plt.subplots(1, 5, figsize=(12, 3), layout="constrained")
        for ax, title, shape in zip(
            axes,
            ("donor", "aggregated", "placed", "pre repair", "repaired"),
            (
                part["donor"],
                part["aggregated"],
                part["placed"],
                [case["stages"]["pre_repair"][j] for j in node["strokes"]],
                [case["stages"]["repaired"][j] for j in node["strokes"]],
            ),
            strict=True,
        ):
            draw_paths(ax, shape, part["box"] if title == "placed" else None)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(
            f"Component {key} in {case['sample']} | Source example {part['sample']}"
        )
        save_png(study, fig, "component-comparison.png")
    for entry in paragraphs:
        fig, axes = plt.subplots(
            1, len(entry["stages"]) + 1, figsize=(12, 3.1), layout="constrained"
        )
        axes[0].imshow(source_image(entry["manuscript"]))
        axes[0].set_title("JaWildText manuscript")
        axes[0].axis("off")
        for ax, (method, paths) in zip(axes[1:], entry["stages"].items(), strict=True):
            draw_paths(ax, paths)
            ax.axis("off")
            ax.set_title(method.replace("_", " "))
        fig.suptitle(f"{entry['writer']} | page {entry['page']} | {entry['direction']}")
        save_png(study, fig, f"paragraph-{entry['direction']}.png")


def budget_plot(study, summary):
    conditions = sorted(
        {r["budget"] for r in summary},
        key=lambda b: float("inf") if b == "full" else int(b),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), layout="constrained")
    coordinates = range(len(conditions))
    methods = ("hierarchical", "repaired")
    metrics = (
        ("own_chamfer", "Distance to writer's manuscript"),
        ("margin_chamfer", "Rival distance minus writer distance"),
    )
    schedules = (
        ("diverse_first", "Distinct characters first"),
        ("repeats_first", "Repeated characters first"),
    )
    for column, name in enumerate(methods):
        for row, (metric, label) in enumerate(metrics):
            ax = axes[row, column]
            for key, schedule in schedules:
                by_budget = {
                    r["budget"]: float(r[metric])
                    for r in summary
                    if r["stage"] == name and r["schedule"] == key
                }
                ax.plot(
                    coordinates,
                    [by_budget[b] for b in conditions],
                    marker="o",
                    label=schedule,
                )
            ax.set_xticks(list(coordinates), conditions)
            ax.set_xlabel("Adaptation samples per writer")
            ax.set_ylabel(label)
            ax.grid(alpha=0.25)
            if not row:
                ax.set_title(
                    "A | Hierarchical deformation"
                    if column == 0
                    else "F | Components with repair"
                )
            else:
                ax.axhline(0, color="#777", lw=0.8, ls="--")
    axes[0, 0].legend(loc="best", fontsize=8)
    save_png(study, fig, "budget-comparison.png")
