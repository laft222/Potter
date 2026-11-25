"""Locked scan holdouts, seven stage diagnosis, and comparable stroke figures."""

import csv
from collections import defaultdict
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

from ..data import read_json, write_json
from ..phase23.gallery import comparison_sheet, export
from ..phase23.geometry import score
from ..phase25.common import category, clean, cloud, variant_of
from ..phase25.layout import optical_distance
from ..stroke_evaluate import export_csv
from ..stroke_metrics import chamfer
from .direct import paper_folder, scan_crop
from .layout import observations
from .service import Workshop, grid
from .shape import anchored, centered, visible_frame

CODES = ("a", "b", "c", "d")
LABELS = {
    "a": "A  階層変位",
    "b": "B  原稿の軌跡",
    "c": "C  SDT直接生成",
    "d": "D  併用",
    "phase26": "Phase 2.6",
}
STAGES = {
    "source": "実際の原画像",
    "raw": "原稿上の位置に戻した推定軌跡",
    "normalized": "正規化した推定軌跡",
    "learned": "変位学習 A",
    "guard": "構造補正あり",
    "variation": "揺らぎあり",
    "layout": "学習した配置を適用",
}


def doc_curves(g):
    return [np.asarray(s["curve_parameters"]["segments"]) for s in g["strokes"]]


def compare_shape(curves, row):
    actual = np.asarray(row["ink_skeleton"])
    frame = anchored(actual) * 80.0
    normalized = chamfer(cdist(visible_frame(curves), frame))
    return {
        "shape_chamfer": normalized,
        "stroke_count_error": abs(len(curves) - len(row["curves"])),
    }


def benchmark(workshop):
    w = workshop
    locked = set(w.study.spec["held_chars"])
    paper = [r for v in w.paper.values() if v["role"] == "test" for r in v["records"]]
    tablet = w.study.output / "tablet"
    tasks = {
        "strict": [r for r in paper if r["character"] in locked],
        "seen": [r for r in paper if r["character"] not in locked],
        "tablet": read_json(tablet / "25" / "teachers.json"),
    }
    outcomes = []
    adaptations = []
    as_refit = []
    for scope_name, targets in tasks.items():
        scope = w.scope(scope_name)
        known = {r["character"] for r in scope["support"]}
        if scope_name == "seen":
            targets = [r for r in targets if r["character"] in known]
        query = sorted({r["character"] for r in targets})
        direct = scope["direct"].generate(query)
        predicted = {}
        for m in CODES:
            predicted[m] = {c: w.glyph(c, m, scope, raw=direct.get(c)) for c in query}
        extra = {
            "strict": [c for c in query if c in locked],
            "seen": [],
            "tablet": query,
        }[scope_name]
        synthetic = (
            scope["direct"].generate(extra, conditioning="curves") if extra else {}
        )
        for row in targets:
            c = row["character"]
            exemplar_status = "seen" if c in known else "unseen"
            for m in CODES:
                paths, route = predicted[m][c]
                basic = compare_shape(paths, row)
                # The image has no recorded stroke order. Compare to its inferred trajectories separately.
                ordered = score(paths, [np.asarray(x) for x in row["image_curves"]])
                outcomes.append(
                    {
                        "scope": scope_name,
                        "writer": row["writer"],
                        "character": c,
                        "index": row["index"],
                        "status": exemplar_status,
                        "method": m,
                        "route": route["route"],
                        **basic,
                        **{
                            k: ordered[k]
                            for k in (
                                "matched_chamfer",
                                "start_error_matched",
                                "end_error_matched",
                                "ordered_comparable",
                                "self_crossings",
                            )
                        },
                    }
                )
            if c in synthetic and synthetic[c]["curves"] and direct[c]["curves"]:
                adaptations.append(
                    {
                        "scope": scope_name,
                        "writer": row["writer"],
                        "character": c,
                        "index": row["index"],
                        "scan_crop": compare_shape(
                            [np.asarray(x) for x in direct[c]["curves"]], row
                        )["shape_chamfer"],
                        "rendered_support": compare_shape(
                            [np.asarray(x) for x in synthetic[c]["curves"]], row
                        )["shape_chamfer"],
                    }
                )
            for branch in ("curves", "image_curves"):
                as_refit.append(
                    {
                        "scope": scope_name,
                        "writer": row["writer"],
                        "character": c,
                        "index": row["index"],
                        "estimator": branch,
                        **compare_shape([np.asarray(x) for x in row[branch]], row),
                    }
                )
        print("shape", scope_name, len(targets), len(query), flush=True)
    output = w.study.output
    export_csv(output / "characters.csv", outcomes)
    export_csv(output / "sdt-conditioning.csv", adaptations)
    export_csv(output / "refit.csv", as_refit)
    group = defaultdict(list)
    for r in outcomes:
        group[r["scope"], r["status"], r["method"]].append(r)
    averages = []
    for (scope, status, method), rows in sorted(group.items()):
        averages.append(
            {
                "scope": scope,
                "status": status,
                "method": method,
                "count": len(rows),
                **{
                    k: mean(r[k] for r in rows)
                    for k in (
                        "shape_chamfer",
                        "matched_chamfer",
                        "start_error_matched",
                        "end_error_matched",
                        "stroke_count_error",
                        "ordered_comparable",
                        "self_crossings",
                    )
                },
                "empty_fallbacks": sum(
                    r["route"] == "empty_sdt_fallback" for r in rows
                ),
            }
        )
    export_csv(output / "methods.csv", averages)
    write_json(
        output / "benchmark.json",
        {
            "summary": averages,
            "sdt_conditioning": {
                scope: {
                    "count": len(q),
                    "scan_crop": mean(r["scan_crop"] for r in q),
                    "rendered_support": mean(r["rendered_support"] for r in q),
                }
                for scope in ("strict", "tablet")
                if (q := [r for r in adaptations if r["scope"] == scope])
            },
            "refit_chamfer": {
                label: mean(
                    r["shape_chamfer"] for r in as_refit if r["estimator"] == label
                )
                for label in ("curves", "image_curves")
            },
        },
    )


def source_text(workshop, folder):
    meta = read_json(folder / "ocr.json")
    # Keep the indexes and original line breaks, replacing unsupported placeholders without evaluating them.
    text = "\n".join(
        "".join(c if c in workshop.composer.glyphs else "、" for c in clean(line))
        for line in meta["text"].splitlines()
    )
    return meta, text


def doc_layout(doc, rows, obs, direction):
    y = {r["index"]: r for r in obs["glyphs"]}
    axis = int(direction == "vertical")
    all_points = {}
    widths = []
    heights = []
    baseline = []
    for r in rows:
        i = r["index"]
        if (
            i >= len(doc["glyphs"])
            or doc["glyphs"][i]["character"] != r["character"]
            or i not in y
        ):
            continue
        vertex = cloud(doc_curves(doc["glyphs"][i]), 40)
        all_points[i] = vertex
        target = np.exp(y[i]["target"][:2]) * 80.0
        extent = np.ptp(vertex, axis=0)
        widths.append((r["character"], float(target[0]), float(extent[0])))
        heights.append((r["character"], float(target[1]), float(extent[1])))
        baseline.append(
            (r["line"], r["character"], i, float(vertex[:, 1 - axis].mean()))
        )
    gaps = []
    for item in obs["gaps"]:
        a, b = item["left_index"], item["right_index"]
        if a in all_points and b in all_points:
            gap, _, _ = optical_distance(all_points[a], all_points[b], axis)
            gaps.append((item["left"] + item["right"], item["optical_gap"], gap))
    center_rows = []
    line_values = defaultdict(list)
    for row in baseline:
        line_values[row[0]].append(row)
    for values in line_values.values():
        center = np.median(
            [r[3] for r in values if category(r[1]) == "kanji"]
            or [r[3] for r in values]
        )
        center_rows.extend(
            (c, y[i]["target"][2] * 80.0, v - center) for _, c, i, v in values
        )
    return {"width": widths, "height": heights, "gap": gaps, "baseline": center_rows}


def layout_benchmark(w):
    out = w.study.output
    tablet = out / "tablet"
    pages = [
        (
            "tablet-horizontal",
            tablet / "25",
            read_json(tablet / "25" / "teachers.json"),
            "tablet",
        ),
        (
            "tablet-vertical",
            tablet / "62",
            read_json(tablet / "62" / "teachers.json"),
            "tablet",
        ),
    ]
    for writer, slot in w.paper.items():
        if slot["role"] == "test" and len(slot["records"]) >= 5:
            pages.append(
                (writer, paper_folder(w.study, writer), slot["records"], "seen")
            )
    tables = []
    for name, folder, records, scope in pages:
        meta, text = source_text(w, folder)
        obs = observations(records, w.gen, meta["orientation"])
        if not obs:
            continue
        request = {
            "text": text,
            "scope": scope,
            "direction": meta["orientation"],
            "columns": 40,
            "seed": w.model["seed"],
            "variation": 0.0,
            "reflow": False,
        }
        for method, layout, label in (
            ("phase26", True, "phase26"),
            ("a", True, "a_new_layout"),
            ("d", True, "d_new_layout"),
        ):
            doc = w.render({**request, "method": method, "layout": layout})
            groups = doc_layout(doc, records, obs, meta["orientation"])
            for metric, rows in groups.items():
                tables.extend(
                    {
                        "page": name,
                        "direction": meta["orientation"],
                        "method": label,
                        "metric": metric,
                        "text": c,
                        "observed": a,
                        "prediction": b,
                        "absolute_error": abs(a - b),
                    }
                    for c, a, b in rows
                )
    export_csv(out / "layout.csv", tables)
    found = defaultdict(list)
    for row in tables:
        group = "paper" if row["page"].startswith("handwriting") else row["page"]
        found[group, row["method"], row["metric"]].append(row)
    summary = [
        {
            "corpus": group,
            "method": m,
            "metric": metric,
            "count": len(rows),
            "absolute_error": mean(r["absolute_error"] for r in rows),
            "observed_std": float(np.std([r["observed"] for r in rows])),
            "predicted_std": float(np.std([r["prediction"] for r in rows])),
        }
        for (group, m, metric), rows in sorted(found.items())
    ]
    write_json(out / "layout-summary.json", summary)
    make_histograms(out, tables)


def make_histograms(output, rows):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for ax, metric in zip(axs, ("height", "width", "gap"), strict=True):
        data = [
            r
            for r in rows
            if r["metric"] == metric and r["page"].startswith("handwriting")
        ]
        base = [r for r in data if r["method"] == "phase26"]
        lines = {
            "Observed scans": [r["observed"] for r in base],
            "Phase 2.6": [r["prediction"] for r in base],
            "Phase 2.7 layout": [
                r["prediction"] for r in data if r["method"] == "d_new_layout"
            ],
        }
        for label, values in lines.items():
            ax.hist(
                values,
                bins=np.linspace(-8, 132, 29),
                density=True,
                histtype="step",
                linewidth=1.8,
                label=label,
            )
        ax.set_title(metric.capitalize())
        ax.set_xlabel("Units (median observed kanji height = 80)")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Density")
    axs[-1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(output / "layout-distributions.png", dpi=165)
    plt.close(fig)


def stages(w):
    study = w.study
    output = study.output / "stages"
    writer = study.spec["audit_writer"]
    folder = paper_folder(study, writer)
    records = w.paper[writer]["records"]
    meta, text = source_text(w, folder)
    entries = [
        (
            r["character"],
            r["line"],
            r["index"] - min(t["index"] for t in records if t["line"] == r["line"]),
        )
        for r in records
    ]
    native = [[np.asarray(p) for p in r["image_curves"]] for r in records]
    observed = observations(records, w.gen)
    em = observed["em_pixels"]
    actual = [
        [p * np.asarray(r["page_scale"]) + np.asarray(r["page_offset"]) for p in paths]
        for r, paths in zip(records, native, strict=True)
    ]
    extra = {"method": "audit", "model_sha256": w.sha}
    make = lambda paths: w.document(
        text,
        entries,
        paths,
        [{"route": "stage_audit"} for _ in entries],
        w.model["seed"],
        "horizontal",
        extra,
        keep_page=False,
    )
    docs = {
        "raw": make([[p * 80 / em for p in a] for a in actual]),
        "normalized": make(grid([centered(x) for x in native], entries)),
    }
    req = {
        "text": text,
        "scope": "strict",
        "method": "a",
        "columns": 40,
        "reflow": False,
    }
    for key, guard, var, layout in (
        ("learned", False, 0.0, False),
        ("guard", True, 0.0, False),
        ("variation", True, 0.35, False),
        ("layout", True, 0.35, True),
    ):
        doc = w.render({**req, "guard": guard, "variation": var, "layout": layout})
        docs[key] = make([doc_curves(doc["glyphs"][r["index"]]) for r in records])
    stage_rows = []
    stage_gaps = []
    for key, doc in docs.items():
        export(output, key, doc)
        indexes = {
            r["index"]: cloud(doc_curves(g), 40)
            for r, g in zip(records, doc["glyphs"], strict=True)
        }
        for pair in observed["gaps"]:
            a, b = pair["left_index"], pair["right_index"]
            if a in indexes and b in indexes:
                d, low, _ = optical_distance(indexes[a], indexes[b])
                stage_gaps.append(
                    {
                        "stage": key,
                        "left": pair["left"],
                        "right": pair["right"],
                        "observed": pair["optical_gap"],
                        "optical_gap": d,
                        "minimum": low,
                    }
                )
        for r, g in zip(records, doc["glyphs"], strict=True):
            paths = doc_curves(g)
            extent = np.ptp(cloud(paths, 36), axis=0)
            lines = [cloud([p], 30) for p in paths]
            chord = [np.linalg.norm(p[0] - p[-1]) for p in lines]
            length = [np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in lines]
            by = pairs_clearance(lines)
            stage_rows.append(
                {
                    "stage": key,
                    "character": r["character"],
                    "index": r["index"],
                    "width": float(extent[0]),
                    "height": float(extent[1]),
                    "ink_area_ratio": r["ink_amount"] / em**2 if key == "raw" else None,
                    "inside_gap": by,
                    "arc_to_chord": float(np.sum(length) / max(sum(chord), 1.0)),
                    "equal_width_area_proxy": float(np.sum(length) * 3.2 / 80**2),
                    **compare_shape(paths, r),
                }
            )
    export_csv(output / "glyphs.csv", stage_rows)
    export_csv(output / "spacing.csv", stage_gaps)
    write_json(
        output / "stages.json",
        {
            "source_sha256": meta["source"]["image_sha256"],
            "writer": writer,
            "reliable_regions": len(records),
            "stages": {
                k: {
                    "shape_chamfer": mean(
                        r["shape_chamfer"] for r in stage_rows if r["stage"] == k
                    ),
                    "height_std": float(
                        np.std([r["height"] for r in stage_rows if r["stage"] == k])
                    ),
                    "width_std": float(
                        np.std([r["width"] for r in stage_rows if r["stage"] == k])
                    ),
                    "mean_gap": mean(
                        r["optical_gap"] for r in stage_gaps if r["stage"] == k
                    ),
                }
                for k in docs
            },
        },
    )
    comparison_sheet(output, "stroke-stages", [(STAGES[k], v) for k, v in docs.items()])
    source = folder.parent.parent / "sources" / f"{writer}.jpg"
    with Image.open(source) as im:
        im = im.convert("RGB")
        im.thumbnail((1600, 600))
        im.save(output / "original.png")
    with (
        Image.open(output / "stroke-stages.png") as drawing,
        Image.open(output / "original.png") as original,
    ):
        sheet = Image.new(
            "RGB",
            (
                max(drawing.width, original.width) + 22,
                drawing.height + original.height + 82,
            ),
            "white",
        )
        from PIL import ImageDraw, ImageFont

        ImageDraw.Draw(sheet).text(
            (20, 12),
            "Original handwriting · IngCrowd / CC BY-NC 4.0",
            font=ImageFont.load_default(size=20),
            fill="black",
        )
        sheet.paste(original, (11, 43))
        sheet.paste(drawing, (11, original.height + 65))
        sheet.save(output / "comparison.png")


def pairs_clearance(lines):
    values = []
    for i, a in enumerate(lines):
        for b in lines[i + 1 :]:
            low = cdist(a, b).min()
            if low >= 2.0:
                values.append(float(low))
    return mean(values) if values else None


def gallery(w):
    seed = w.model["seed"]
    out = w.study.output / "examples"
    timings = []
    for name, text, scope in (
        ("letter", w.study.spec["letter"], "seen"),
        ("marks", w.study.spec["marks"], "seen"),
        (
            "different-page",
            source_text(w, w.study.output / "tablet" / "25")[1],
            "tablet",
        ),
    ):
        cases = []
        for method in (*CODES, "phase26"):
            t = perf_counter()
            doc = w.render(
                {
                    "text": text,
                    "scope": scope,
                    "method": method,
                    "seed": seed,
                    "columns": 32,
                    "reflow": False,
                }
            )
            timings.append(
                {"passage": name, "method": method, "seconds": perf_counter() - t}
            )
            cases.append((LABELS[method], doc))
            export(out / name, method, doc)
        comparison_sheet(out / name, "comparison", cases)
        if name == "letter":
            variants = []
            for guard in (False, True):
                doc = w.render(
                    {"text": text, "method": "b", "guard": guard, "seed": seed}
                )
                variants.append(("構造補正あり" if guard else "原稿優先", doc))
            comparison_sheet(out / name, "structure", variants)
    export_csv(w.study.output / "timings.csv", timings)


def glyph_sheets(w):
    for protocol in ("seen", "strict"):
        scope = w.scope(protocol)
        approved = read_json(w.study.base / w.study.spec["evaluation_crop_audit"])[
            "decisions"
        ][protocol]
        known = scope["examples"].by_char
        rows = {}
        for page in w.paper.values():
            for r in page["records"] if page["role"] == "test" else ():
                if (protocol == "seen" and r["character"] in known) or (
                    protocol == "strict"
                    and r["character"] in w.study.spec["held_chars"]
                ):
                    if (
                        not approved.get(r["writer"], {})
                        .get(str(r["index"]), {})
                        .get("accepted")
                    ):
                        continue
                    rows.setdefault(r["character"], r)
        chosen = list(rows.values())[:8]
        text = "".join(r["character"] for r in chosen)
        out = w.study.output / "examples" / protocol
        out.mkdir(parents=True, exist_ok=True)
        caption = []
        for m in CODES:
            doc = w.render(
                {"text": text, "method": m, "scope": protocol, "layout": False}
            )
            caption.append((LABELS[m], doc))
        comparison_sheet(out, "curves", caption)
        with Image.open(out / "curves.png") as curves:
            raw = Image.new("RGB", (curves.width, curves.height + 124), "white")
            from PIL import ImageDraw, ImageFont

            ImageDraw.Draw(raw).text(
                (16, 10),
                "Held-out scan crops · IngCrowd / CC BY-NC 4.0",
                fill="black",
                font=ImageFont.load_default(size=16),
            )
            cell = curves.width // len(chosen)
            for j, r in enumerate(chosen):
                with Image.open(
                    paper_folder(w.study, r["writer"]) / "working.png"
                ) as img:
                    patch = Image.fromarray(
                        np.round(scan_crop(img, r) * 255).astype("uint8")
                    ).convert("RGB")
                raw.paste(patch, (cell * j + (cell - 64) // 2, 42))
            raw.paste(curves, (0, 124))
            raw.save(out / "comparison.png")


def controls(w):
    out = w.study.output
    held = set(w.study.spec["held_chars"])
    benchmarks = []
    stored = {}
    for page in w.paper.values():
        if page["role"] != "test":
            continue
        for row in page["records"]:
            c = row["character"]
            if c not in held:
                continue
            if c not in stored:
                stored[c] = {
                    "kanjivg": [s.cubics for s in w.gen.glyphs[c].strokes],
                    "canonical": w.gen.canonical(c)[0],
                    "phase26": doc_curves(
                        w.render({"text": c, "method": "phase26"})["glyphs"][0]
                    ),
                }
            for k, curves in stored[c].items():
                benchmarks.append(
                    {
                        "writer": row["writer"],
                        "character": c,
                        "index": row["index"],
                        "method": k,
                        **compare_shape(curves, row),
                    }
                )
    export_csv(out / "baselines.csv", benchmarks)
    a = defaultdict(list)
    for row in benchmarks:
        a[row["method"]].append(row["shape_chamfer"])
    write_json(
        out / "baselines.json",
        {k: {"n": len(x), "mean": mean(x)} for k, x in a.items()},
    )
    types = defaultdict(list)
    with (out / "characters.csv").open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            c = r["character"]
            part = variant_of(c, w.composer.glyphs)
            group = part[1] if part else category(c)
            types[r["scope"], r["method"], group].append(r)
    export_csv(
        out / "scripts.csv",
        [
            {
                "scope": case,
                "method": m,
                "script_or_mark": g,
                "count": len(values),
                "shape_chamfer": mean(float(r["shape_chamfer"]) for r in values),
                "stroke_count_error": mean(
                    float(r["stroke_count_error"]) for r in values
                ),
            }
            for (case, m, g), values in sorted(types.items())
        ],
    )


def crop_audit(w):
    out = w.study.output
    index = read_json(w.study.base / w.study.spec["evaluation_crop_audit"])
    decision = index["decisions"]
    counts = {}
    for scope, rows in decision.items():
        records = [v for line in rows.values() for v in line.values()]
        counts[scope] = {
            "audited": len(records),
            "accepted": sum(r["accepted"] for r in records),
        }
    groups = defaultdict(list)
    included = []
    for file in ("characters.csv", "baselines.csv"):
        with (out / file).open(encoding="utf-8-sig") as stream:
            for r in csv.DictReader(stream):
                scope = r.get("scope", "strict")
                item = decision.get(scope, {}).get(r["writer"], {}).get(r["index"])
                if (
                    not item
                    or not item["accepted"]
                    or item["character"] != r["character"]
                ):
                    continue
                groups[scope, r["method"]].append(float(r["shape_chamfer"]))
                included.append(
                    {
                        k: r[k]
                        for k in (
                            "writer",
                            "character",
                            "index",
                            "method",
                            "shape_chamfer",
                        )
                    }
                    | {"scope": scope}
                )
    summary = [
        {"scope": s, "method": m, "n": len(x), "shape_chamfer": mean(x)}
        for (s, m), x in sorted(groups.items())
    ]
    export_csv(out / "audited-characters.csv", included)
    write_json(out / "crop-audit.json", {**index, "counts": counts, "summary": summary})


def run(study):
    w = Workshop(study)
    benchmark(w)
    layout_benchmark(w)
    stages(w)
    gallery(w)
    controls(w)
    crop_audit(w)
    glyph_sheets(w)
