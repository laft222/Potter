"""Rebuild the audit and paper figures from the previous run data."""

import csv
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image
from scipy.ndimage import distance_transform_edt

from ..data import atomic_bytes, digest, read_json, write_json
from ..phase14.visuals import FONT
from .render import pure_svg, rasterize_svg


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def ink_stats(path):
    pixels = np.asarray(Image.open(path).convert("RGB"))
    paper = pixels[0, 0]
    ink = np.max(pixels, axis=-1) < 180
    mask = distance_transform_edt(ink) >= 2
    interior = pixels[mask]
    colors = Counter(map(tuple, interior.tolist()))
    return {
        "file": str(path),
        "paper_rgb": paper.tolist(),
        "interior_sample_count": len(interior),
        "interior_rgb_unique": len(colors),
        "dominant_interior_rgb": [list(c) for c, _ in colors.most_common(4)],
        "interior_definition": "RGB channels below 180 and at least 2 pixel-centers inside thresholded region",
    }


def build(root, out):
    out.mkdir(parents=True, exist_ok=True)
    doc = read_json(root / "phase2.1/letter/natural/uniform.json")
    svg = out / "pure-letter.svg"
    atomic_bytes(svg, pure_svg(doc))
    rasterize_svg(svg, out / "pure-letter.png", dpi=288)
    audit = [
        ink_stats(p)
        for p in (
            root / "phase2.1/letter/natural/uniform.png",
            root / "phase2.1/letter/natural/motion.png",
            out / "pure-letter.png",
        )
    ]
    write_json(
        out / "render-audit.json",
        {
            "samples": audit,
            "source_sha256": digest(root / "phase2.1/letter/natural/uniform.json"),
            "note": "Threshold test is approximate; Cairo/browser anti-aliasing affects edges, especially at small scales.",
        },
    )
    files = {
        "models": root / "phase2/benchmark/methods.csv",
        "variation": root / "phase2.1/repetition.csv",
        "adapt": root / "phase2.1/writers/metrics.csv",
        "guard": root / "phase1.2/benchmark/report.json",
    }
    models = rows(files["models"])
    test = [r for r in models if r["subset"] == "test" and r["style"] == "faithful"]
    budget = [
        next(
            r
            for r in test
            if r["method"] == "gnn" and r["case"] == "all" and r["budget"] == str(k)
        )
        for k in (50, 100, 300, 1000, "all")
    ]
    methods = [r for r in test if r["budget"] == "all" and r["case"] == "all"]
    components = [
        r
        for r in test
        if r["budget"] == "all"
        and r["method"] == "gnn"
        and r["case"] in {"parts_seen", "parts_mixed"}
    ]
    variation = rows(files["variation"])
    adaptation = [
        r
        for r in rows(files["adapt"])
        if r["subset"].startswith("unseen_")
        and r["method"] == "hierarchical"
        and r["style"] == "faithful"
        and r["case"] == "all"
    ]
    guard = read_json(files["guard"])["variation"]
    write_json(
        out / "figure-data.json",
        {
            "input_sha256": {k: digest(p) for k, p in files.items()},
            "budget": budget,
            "methods": methods,
            "components": components,
            "variation": variation,
            "adaptation": adaptation,
            "guard": guard["summary"],
        },
    )
    if FONT.is_file():
        font_manager.fontManager.addfont(str(FONT))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(FONT)
        ).get_name()
    plt.rcParams.update(
        {
            "svg.fonttype": "path",
            "svg.hashsalt": "phase22",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(12, 11), layout="constrained")
    teal, amber = "#147c78", "#af5f37"
    ax = axes[0, 0]
    ax.plot(range(5), [float(r["stroke_chamfer"]) for r in budget], "-o", color=teal)
    ax.set(
        xticks=range(5),
        xticklabels=[r["budget"] for r in budget],
        title="A  教師字数と未知224字の誤差",
        ylabel="筆画Chamfer",
    )
    ax = axes[0, 1]
    ax.bar(
        range(len(methods)), [float(r["stroke_chamfer"]) for r in methods], color=teal
    )
    ax.set(
        xticks=range(len(methods)),
        xticklabels=[r["method"].replace("stroke_", "") for r in methods],
        title="B  学習方式別の誤差",
        ylabel="筆画Chamfer",
    )
    ax.tick_params(axis="x", rotation=25)
    ax = axes[1, 0]
    for label, col in (("legacy", amber), ("new", teal)):
        levels = sorted({float(r["strength"]) for r in variation})
        values = [
            np.mean(
                [
                    float(r["shape_affine_removed_pair_distance"])
                    for r in variation
                    if r["method"] == label and float(r["strength"]) == s
                ]
            )
            for s in levels
        ]
        ax.plot(levels, values, "-o", color=col, label=label)
    ax.set(
        title="C  揺らぎ強度と字形変動",
        xlabel="設定強度",
        ylabel="アフィン除去後の距離",
    )
    ax.legend()
    ax = axes[1, 1]
    ax.bar(
        range(len(components)),
        [float(r["stroke_chamfer"]) for r in components],
        color=[teal, amber],
    )
    ax.set(
        xticks=range(len(components)),
        xticklabels=[
            f"{'全既知' if r['case'] == 'parts_seen' else '未知要素あり'} ({r['count']}字)"
            for r in components
        ],
        title="D  構成要素の学習有無",
        ylabel="筆画Chamfer",
    )
    ax = axes[2, 0]
    for label, col in (("tegomin", teal), ("tekitou", amber)):
        subset = sorted(
            (r for r in adaptation if r["subset"].endswith(label)),
            key=lambda r: int(r["budget"]),
        )
        ax.plot(
            [int(r["budget"]) for r in subset],
            [float(r["stroke_chamfer"]) for r in subset],
            "-o",
            color=col,
            label=label,
        )
    ax.set(title="E  取り置き書体への適応", xlabel="適応用見本数", ylabel="筆画Chamfer")
    ax.legend()
    ax = axes[2, 1]
    counts = [
        guard["summary"][k]["problematic_count"] for k in ("unguarded", "guarded")
    ]
    ax.bar([0, 1], counts, color=[amber, teal])
    ax.set(
        xticks=[0, 1],
        xticklabels=["制約なし", "制約あり"],
        title="F  構造異常を検出した変種（Phase 1.2）",
        ylabel="件数 / 240",
    )
    for a in axes.flat:
        a.grid(axis="y", alpha=0.18)
        a.set_axisbelow(True)
    fig.savefig(out / "research.png", dpi=170)
    fig.savefig(out / "research.svg", metadata={"Date": None})
    plt.close(fig)
