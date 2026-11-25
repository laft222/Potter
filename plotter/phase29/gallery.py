"""Build comparison sheets and plots directly from the rendered coordinates and experiment logs."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..data import read_json, write_json
from ..phase23.gallery import comparison_sheet, export
from . import METHODS


def figures(study, directory):
    with (study.out / "methods.csv").open(encoding="utf-8-sig") as file:
        methods = list(csv.DictReader(file))
    with (study.out / "writer-identification.csv").open(encoding="utf-8-sig") as file:
        styles = list(csv.DictReader(file))
    with (study.out / "anchors.csv").open(encoding="utf-8-sig") as file:
        anchors = list(csv.DictReader(file))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), layout="constrained")
    names = [r["method"].upper() for r in methods]
    vals = [float(r["sibling_log_ratio_error"]) for r in methods]
    axes[0].bar(names, vals, color="#287568")
    axes[0].set_title("Sibling size ratio error")
    axes[0].set_ylabel("Mean absolute log-ratio error")
    if styles:
        values = [float(r["identification"]) * 100 for r in styles]
        axes[1].bar([r["method"].upper() for r in styles], values, color="#287568")
        axes[1].axhline(50, color="#6a6a6a", linewidth=1, linestyle="--")
        axes[1].set_ylim(0, 100)
        axes[1].set_ylabel("Two-writer accuracy (%)")
    axes[1].set_title("Writer discrimination")
    axes[2].plot(
        [float(r["anchor"]) for r in anchors],
        [float(r["pixel_chamfer"]) for r in anchors],
        color="#287568",
        marker="o",
    )
    axes[2].set_xticks([0, 0.33, 0.67, 1.0])
    axes[2].set_xlabel("Anchor to the reference coordinates")
    axes[2].set_ylabel("Image Chamfer")
    axes[2].set_title("Unseen kanji, E")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(directory / "metrics.png", dpi=150)
    fig.savefig(directory / "metrics.svg")
    plt.close(fig)
    with (study.out / "stages.csv").open(encoding="utf-8-sig") as file:
        stages = list(csv.DictReader(file))
    native = [float(r["native_aspect"]) for r in stages]
    placed = [float(r["planned_aspect"]) for r in stages]
    lo, hi = min(native + placed), max(native + placed)
    fig, ax = plt.subplots(figsize=(5.0, 4.1), layout="constrained")
    ax.plot([lo, hi], [lo, hi], "--", color="#747474", linewidth=1)
    ax.scatter(native, placed, s=17, alpha=0.53, color="#287568")
    ax.set_xlabel("Observed donor log(width / height)")
    ax.set_ylabel("Phase 2.8 planned log(width / height)")
    ax.set_title("Changes from donor to placed component")
    fig.savefig(directory / "aspect.png", dpi=150)
    fig.savefig(directory / "aspect.svg")
    plt.close(fig)


def gallery(study, engine):
    directory = study.out / "examples"
    directory.mkdir(parents=True, exist_ok=True)
    plans = (
        (
            "families",
            "\n".join(study.spec["families"]),
            tuple("abcdef"),
            "jawild_8",
            False,
        ),
        ("complex", study.spec["complex"], tuple("abef"), "jawild_8", True),
        ("letter", study.spec["letter"], tuple("aef"), "jawild_8", True),
    )
    for name, text, methods, writer, whole in plans:
        cards = [
            (
                METHODS[m],
                engine.render(
                    {"text": text, "method": m, "writer": writer, "layout": whole}
                ),
            )
            for m in methods
        ]
        comparison_sheet(directory, name, cards)
        if name == "letter":
            for method, (_, doc) in zip(methods, cards, strict=True):
                export(directory / method, "letter", doc)
        print(name, flush=True)
    examples = {}
    for c in "林森謝議":
        record = engine.inspect(c, "e", "jawild_8")
        lists = []
        for n in record["nodes"]:
            if n["kind"] == "component" and n["planned_box"]:
                own = np.asarray(n["planned_box"])
                parent = np.asarray(record["nodes"][n["parent"]]["planned_box"])
                ratio = np.ptp(own, axis=0) / np.maximum(np.ptp(parent, axis=0), 1.0)
                lists.append(
                    {
                        "part": n["element"],
                        "width": float(ratio[0]),
                        "height": float(ratio[1]),
                        "source": n["provenance"],
                    }
                )
        examples[c] = lists
    write_json(directory / "part-ratios.json", examples)
    if (study.out / "report.json").is_file():
        figures(study, directory)
        report = read_json(study.out / "report.json")
        write_json(
            directory / "evaluation-summary.json",
            {k: report[k] for k in ("methods", "writer_identification", "anchor")},
        )
