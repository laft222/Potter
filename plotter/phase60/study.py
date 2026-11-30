"""Reproduce the Phase 6.0 document and calibration comparisons."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..data import atomic_bytes
from ..studio.service import Service
from .calibration import pattern
from .compiler import MODES
from .profile import default_profile
from .service import dumps, manifest, plan

CASES = {
    "hiragana": ("ありがとうございます。\nまたおあいしましょう。", "horizontal", "A5"),
    "kanji": ("議論を経て複雑な構造を整理します。", "horizontal", "A5"),
    "letter": (
        "拝啓\nいつもお世話になっております。\nまたお会いできる日を楽しみにしています。\n敬具",
        "horizontal",
        "A5",
    ),
    "vertical": ("お元気ですか。\nまたお会いしましょう。", "vertical", "postcard"),
    "long": ("雨の日は、手紙をゆっくり書きます。\n" * 27, "horizontal", "postcard"),
}
PALETTE = ("#217963", "#a85f3b", "#426b9c", "#825794")


def stroke_record(phase):
    return [np.asarray(s) for s in phase["ideal"]]


def draw_layout(ax, job, cfg):
    from matplotlib.patches import Polygon, Rectangle

    w, h = job["verification"]["paper_mm"]
    paper = cfg.page_to_tip([[0, 0], [w, 0], [w, h], [0, h]])
    lower, upper = np.asarray(cfg.writing_min_mm), np.asarray(cfg.writing_max_mm)
    ax.add_patch(
        Polygon(paper, facecolor="#f2f1dc", edgecolor="#8c976f", lw=0.9, alpha=0.6)
    )
    ax.add_patch(Rectangle((0, 0), 180, 180, fill=False, edgecolor="#364e45", lw=1.1))
    ax.add_patch(
        Rectangle(
            lower, *(upper - lower), fill=False, edgecolor="#458d7c", ls="--", lw=0.85
        )
    )
    before = stroke_record(job)
    for stroke in before:
        ax.plot(stroke[:, 1], stroke[:, 2], color="#557499", lw=1.8, alpha=0.35)
    offset = np.asarray(cfg.tip_offset_mm)
    for row in job["verification"]["timeline"]:
        if row["mode"] not in {"air", "draw"}:
            continue
        a, b = np.array([row["from"], row["to"]]) + offset
        ink = row["mode"] == "draw"
        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color="#195e4f" if ink else "#aa7747",
            lw=0.7 if ink else 0.45,
            ls="-" if ink else "--",
            alpha=1 if ink else 0.54,
        )
    ax.set_xlim(-4, max(184, float(paper[:, 0].max()) + 3))
    ax.set_ylim(min(-4, float(paper[:, 1].min()) - 3), 184)
    ax.set_aspect("equal")
    ax.set_title(f"{job['case']}  ·  page {job['page']}", fontsize=10)
    ax.set_xlabel("X (mm)")
    ax.grid(alpha=0.18)


def placements(jobs, cfg, out):
    fig, axes = plt.subplots(1, len(jobs), figsize=(12.8, 4.4), layout="constrained")
    for ax, job in zip(axes, jobs, strict=True):
        draw_layout(ax, job, cfg)
    axes[0].set_ylabel("Y (mm)")
    fig.suptitle(
        "A1 mini simulation • paper, writing envelope, ideal (blue), decoded ink (green), air (brown)"
    )
    fig.savefig(out / "paths.png", dpi=175)
    plt.close(fig)


def trace(job, out):
    rows = job["verification"]["timeline"]
    summary = job["stats"]
    axis = np.array([0, *(row["end_s"] for row in rows)])
    xyz = np.array([rows[0]["from"], *(row["to"] for row in rows)])
    t, velocity, acceleration = [], [], []
    for row in rows:
        start, end = row["start_s"], row["end_s"]
        up, down = row["accel_s"], row["decel_s"]
        v0, peak, v1 = row["entry_mm_s"], row["peak_mm_s"], row["exit_mm_s"]
        t.extend([start, start + up, end - down, end])
        velocity.extend([v0, peak, peak, v1])
        acceleration.extend(
            [
                (peak - v0) / up if up > 1e-6 else 0,
                0,
                (v1 - peak) / down if down > 1e-6 else 0,
                0,
            ]
        )
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True, layout="constrained")
    for j, label in enumerate(("X", "Y")):
        axes[0].plot(axis, xyz[:, j], color=PALETTE[j], lw=0.95, label=label)
    axes[0].legend(loc="upper right")
    axes[0].set_ylabel("Nozzle XY (mm)")
    axes[1].plot(axis, xyz[:, 2], color=PALETTE[1], lw=1.1)
    axes[1].set_ylabel("Nozzle Z (mm)")
    axes[2].plot(t, velocity, color=PALETTE[0], lw=0.85, label="A1 model, XYZ")
    for i, source in enumerate(stroke_record(job)):
        v = np.linalg.norm(np.diff(source[:, 1:3], axis=0), axis=1) / np.maximum(
            np.diff(source[:, 0]), 1e-6
        )
        axes[2].plot(
            source[1:, 0],
            v,
            color=PALETTE[2],
            alpha=0.6,
            lw=0.7,
            label="Phase 4.0 contact, XY" if i == 0 else None,
        )
    axes[2].legend(loc="upper right")
    axes[2].set_ylabel("Speed (mm/s)")
    # Constant segment accelerations, excluding the unresolved blend trajectory at junctions.
    axes[3].step(t, acceleration, where="post", color=PALETTE[3], lw=0.65)
    axes[3].set_ylabel("Tangential accel.\n(mm/s²)")
    axes[3].set_xlabel("Seconds (each model begins at t = 0)")
    for ax in axes:
        ax.grid(alpha=0.17)
    fig.suptitle(
        f"{job['case']} • simulated {summary['seconds']:.1f} s / ideal {job['ideal_seconds']:.1f} s"
    )
    fig.savefig(out / "trajectory.png", dpi=165)
    plt.close(fig)


def pressure_comparison(jobs, out):
    fig, (axis, durations) = plt.subplots(
        1,
        2,
        figsize=(10.2, 4),
        layout="constrained",
        gridspec_kw={"width_ratios": [2, 1]},
    )
    source = stroke_record(jobs[0])[0]
    xy = source[:, 1:3]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    axis.plot(
        arc / arc[-1],
        source[:, 3],
        alpha=0.72,
        color="#242d2b",
        ls="--",
        lw=1.25,
        label="Phase 4.0 target",
    )
    for i, job in enumerate(jobs):
        moves = [
            r for r in job["verification"]["timeline"] if r["mode"] in ("lower", "draw")
        ]
        target = np.array([r["to"] for r in moves])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(target[:, :2], axis=0), axis=1))]
        axis.plot(
            s / s[-1],
            [r["relative_pressure_command"] for r in moves],
            lw=1.1,
            color=PALETTE[i],
            label=job["mode"],
        )
    axis.set(
        xlabel="Fraction of contact arc", ylabel="Relative pressure", ylim=(-0.02, 1.03)
    )
    axis.legend(loc="upper right", fontsize=8)
    axis.grid(alpha=0.18)
    names = [j["mode"] for j in jobs]
    duration = [j["stats"]["seconds"] for j in jobs]
    durations.barh(names, duration, color=PALETTE)
    durations.set(xlabel="Simulated seconds", title="Same centerline")
    fig.suptitle("Virtual Z mapping • calibrated force data not available")
    fig.savefig(out / "pressure-comparison.png", dpi=175)
    plt.close(fig)


def study(out):
    out.mkdir(parents=True, exist_ok=True)
    cfg = default_profile()
    service = Service("phase50.toml")
    defaults = service.metadata()["project"]
    jobs = []
    comparisons = []
    try:
        for kind in ("line", "circle", "grid", "curve", "speed", "pressure"):
            track = pattern(kind)
            modes = MODES if kind == "curve" else ("response",)
            for mode in modes:
                job = plan(track, cfg, mode)
                job.update(
                    case=kind, page=1, filename=f"{kind}-{mode}.simulation.gcode"
                )
                assert job["verification"]["simulation_ok"], job["verification"][
                    "errors"
                ][:5]
                jobs.append(job)
                if kind == "curve":
                    comparisons.append(job)
        for case, (text, direction, paper) in CASES.items():
            item = service.normalize(
                {
                    **defaults,
                    "text": text,
                    "settings": {
                        **defaults["settings"],
                        "paper": paper,
                        "direction": direction,
                    },
                }
            )
            key, (pages, _) = service.pages(item, lambda: None)
            for index, doc in enumerate(pages):
                track, _ = service.timed(
                    doc, item["settings"], (key, index), lambda: None
                )
                if not track["events"]:
                    continue
                job = plan(track, cfg, "response")
                job.update(
                    case=case,
                    page=index + 1,
                    filename=f"{case}-{index + 1:02d}.simulation.gcode",
                )
                assert job["verification"]["simulation_ok"], job["verification"][
                    "errors"
                ][:5]
                jobs.append(job)
                print(case, index + 1, job["stats"]["blocks"], flush=True)
    finally:
        service.close()
    bad = plan(pattern("circle"), replace(cfg, paper_origin_mm=(151, 168)), "response")
    assert not bad["gcode"] and bad["verification"]["errors"]
    atomic_bytes(out / "rejected.json", dumps(bad["verification"]).encode())
    for job in jobs:
        atomic_bytes(out / job["filename"], job["gcode"].encode())
    locate = lambda name: next(j for j in jobs if j["case"] == name and j["page"] == 1)
    placements(
        [locate(name) for name in ("circle", "hiragana", "letter", "vertical")],
        cfg,
        out,
    )
    trace(locate("hiragana"), out)
    pressure_comparison(comparisons, out)
    with (out / "measurements.csv").open("w", encoding="utf-8", newline="") as f:
        columns = (
            "case",
            "page",
            "mode",
            "contacts",
            "input_samples",
            "draw_blocks",
            "total_blocks",
            "ideal_seconds",
            "simulation_seconds",
            "max_source_xy_error_mm",
            "max_reverse_xy_error_mm",
            "endpoints_mm",
            "input_curve_bound_mm",
            "z_speed_mm_s",
            "command_p_mae",
            "z_penetration_mm",
        )
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for j in jobs:
            stats = j["stats"]
            writer.writerow(
                (
                    j["case"],
                    j["page"],
                    j["mode"],
                    j["contacts"],
                    j["input_contact_samples"],
                    j["draw_moves"],
                    stats["blocks"],
                    j["ideal_seconds"],
                    stats["seconds"],
                    j["reparsed_max_xy_error_mm"],
                    j["reparsed_reverse_error_mm"],
                    j["reparsed_endpoint_error_mm"],
                    j["max_input_curve_bound_mm"],
                    stats["peak_z_mm_s"],
                    stats["command_pressure_mae_at_blocks"],
                    stats["max_penetration_mm"],
                )
            )
    long = [j for j in jobs if j["case"] == "long"]
    atomic_bytes(out / "long-manifest.json", dumps(manifest(long, cfg)).encode())


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, default=Path("runs/phase6.0/study"))
    study(args.parse_args().out)
