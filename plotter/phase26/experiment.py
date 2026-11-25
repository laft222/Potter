"""Phase 2.5 versus Phase 2.6 in documents, held-out scans and the supported repertoire."""

from collections import defaultdict
from itertools import combinations
from statistics import mean
from string import ascii_letters, digits
from xml.etree import ElementTree

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

from ..data import atomic_bytes, read_json, write_json
from ..export import path_data, svg_root, xml
from ..geometry import arc_samples
from ..phase22.render import rasterize_svg
from ..phase23.gallery import comparison_sheet, export
from ..phase24.ocr import ink
from ..phase25.common import EXTRAS, SMALL, bounds, category, clean, cloud, variant_of
from ..phase25.layout import optical_distance
from ..phase25.marks import image_mark
from ..phase25.service import GROUPS
from ..stroke_evaluate import export_csv
from ..stroke_metrics import chamfer
from .external import measure
from .geometry import eligible_seams, intersections, seams, self_count
from .service import Exhibition, stroke_arrays


def shape_frame(points):
    box = bounds(points)
    return 80.0 * (points - box.mean(0)) / max(float(np.ptp(box, axis=0).max()), 0.5)


def curves_of(glyph):
    return [path - np.array(glyph["origin"]) for path in stroke_arrays(glyph)]


def mean_or_none(xs):
    return mean(xs) if len(xs) else None


def glyph_measures(char, before, after, exhibit):
    a, b = (curves_of(g) for g in (before, after))
    ref = [s.cubics for s in exhibit.composer.glyphs[char].strokes]
    values = {
        "strokes": len(a),
        "strokes_refined": 0,
        "p25_seams_over_8": 0,
        "p26_seams_over_8": 0,
        "p25_large_seams": 0,
        "p26_large_seams": 0,
        "changed_intersections": 0,
        "lost_connections": 0,
        "new_self_crossings": 0,
        "p25_mark_near": 0,
        "p26_mark_near": 0,
    }
    modified = []
    local_deltas = []
    for i, (p, q, r) in enumerate(zip(a, b, ref, strict=True)):
        for prefix, curve in (("p25", p), ("p26", q)):
            _, angle = eligible_seams(curve, r)
            values[f"{prefix}_seams_over_8"] += np.count_nonzero(angle >= 8.0)
            values[f"{prefix}_large_seams"] += np.count_nonzero(
                seams(curve).angle >= 52.0
            )
        if p.shape != q.shape or np.max(abs(p - q)) > 1e-6:
            modified.append(i)
            local_deltas.append(chamfer(cdist(arc_samples(p, 32), arc_samples(q, 32))))
    values["strokes_refined"] = len(modified)
    values["mean_modified_stroke_chamfer"] = mean_or_none(local_deltas)
    if modified:
        earlier, later = ([arc_samples(p, 52) for p in seq] for seq in (a, b))
        for i in modified:
            values["new_self_crossings"] += max(
                0, self_count(later[i]) - self_count(earlier[i])
            )
        for i, j in combinations(range(len(a)), 2):
            if i not in modified and j not in modified:
                continue
            values["changed_intersections"] += intersections(
                earlier[i], earlier[j]
            ) != intersections(later[i], later[j])
            values["lost_connections"] += (
                cdist(earlier[i], earlier[j]).min() < 2.5
                and cdist(later[i], later[j]).min() > 3.0
            )
    split = variant_of(char, exhibit.composer.glyphs)
    if split:
        count = split[2]
        for k, paths in (("p25", a), ("p26", b)):
            values[f"{k}_mark_near"] = int(
                cdist(cloud(paths[:count]), cloud(paths[count:])).min() < 3.2
            )
    return values


def normalize_row(row):
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}


def document_measures(old, new, exhibit):
    rows = [
        glyph_measures(a["character"], a, b, exhibit)
        for a, b in zip(old["glyphs"], new["glyphs"], strict=True)
    ]
    values = {
        k: sum(row[k] for row in rows)
        for k in rows[0]
        if k != "mean_modified_stroke_chamfer"
    }
    values["glyphs"] = len(rows)
    values["mean_modified_stroke_chamfer"] = mean_or_none(
        [
            x["mean_modified_stroke_chamfer"]
            for x in rows
            if x["mean_modified_stroke_chamfer"] is not None
        ]
    )
    for tag, doc in (("p25", old), ("p26", new)):
        axis = int(doc["coordinate_system"].get("writing_direction") == "vertical")
        penultimate = None
        opt = []
        latin = []
        heights = defaultdict(list)
        for g in doc["glyphs"]:
            points = cloud(stroke_arrays(g), 32)
            heights[category(g["character"])].append(float(np.ptp(points, axis=0)[1]))
            if penultimate and g["line"] == penultimate[0]["line"]:
                v, _, _ = optical_distance(penultimate[1], points, axis)
                opt.append(v)
                if g["column"] - penultimate[0]["column"] == 1 and all(
                    category(x) in ("digit", "latin")
                    for x in (g["character"], penultimate[0]["character"])
                ):
                    latin.append(v)
            penultimate = (g, points)
        values[f"{tag}_mean_optical_gap"] = mean_or_none(opt)
        values[f"{tag}_mean_ascii_inner_gap"] = mean_or_none(latin)
        values[f"{tag}_kana_height_ratio"] = (
            mean(heights["hiragana"]) / mean(heights["kanji"])
            if heights["hiragana"] and heights["kanji"]
            else None
        )
    return normalize_row(values)


def repertoire(study, exhibit):
    chars = dict.fromkeys(exhibit.gen.plan.repertoire)
    chars.update(dict.fromkeys(exhibit.gen.kana_chars))
    chars.update(dict.fromkeys(clean(ascii_letters + digits + EXTRAS)))
    supported = [c for c in chars if c in exhibit.composer.glyphs]
    rows = []
    for start in range(0, len(supported), 125):
        text = "".join(supported[start : start + 125])
        p = {
            "text": text,
            "seed": study.spec["seed"],
            "variation": 0.0,
            "reflow": False,
        }
        a = exhibit.render(p, "legacy")
        b = exhibit.render(p)
        for x, y in zip(a["glyphs"], b["glyphs"], strict=True):
            c = x["character"]
            script = category(c)
            if script == "kanji" and c in exhibit.gen.kana_chars:
                script = "iteration_mark"
            rows.append(
                normalize_row(
                    {
                        "character": c,
                        "category": script,
                        **glyph_measures(c, x, y, exhibit),
                    }
                )
            )
        print(
            f"repertoire {min(start + 125, len(supported))}/{len(supported)}",
            flush=True,
        )
    export_csv(study.output / "repertoire.csv", rows)
    totals = repertoire_totals(rows)
    write_json(
        study.output / "repertoire.json",
        {
            "covered": len(rows),
            "joyo": sum(c in supported for c in exhibit.gen.plan.repertoire),
            "kana": sum(c in supported for c in exhibit.gen.kana_chars),
            "ascii": sum(c in supported for c in ascii_letters + digits),
            "missing": [c for c in chars if c not in supported],
            "by_category": totals,
        },
    )


def repertoire_totals(rows):
    totals = {}
    for key in sorted({r["category"] for r in rows}):
        selected = [r for r in rows if r["category"] == key]
        totals[key] = {
            "glyphs": len(selected),
            **{
                m: sum(r[m] for r in selected)
                for m in rows[0]
                if m not in ("category", "character", "mean_modified_stroke_chamfer")
            },
        }
    return totals


def evaluate_scans(study, exhibit):
    manifest = read_json(study.output / "sources" / "manifest.json")["images"]
    holdout = set(study.spec["holdout_chars"])
    notes = read_json(study.base / study.spec["mark_annotations"])["pages"]
    saved = {}
    observations = []
    accents = []
    adaptation = []
    for writer, item in manifest.items():
        folder = study.output / "pages" / writer
        if (item["role"] != "test" and writer not in exhibit.model["profiles"]) or not (
            folder / "strokes.json"
        ).is_file():
            continue
        with Image.open(folder / "working.png") as img:
            mask = ink(img)
        for row in read_json(folder / "strokes.json"):
            char = row["character"]
            if char not in holdout or "curves" not in row:
                continue
            if char not in saved:
                p = {"text": char, "seed": study.spec["seed"], "variation": 0.0}
                saved[char] = [
                    curves_of(exhibit.render(p, mode)["glyphs"][0])
                    for mode in ("legacy", "refined")
                ]
            if item["role"] == "fit":
                if row["review_pass"]:
                    request = {
                        "text": char,
                        "seed": study.spec["seed"],
                        "variation": 0.0,
                    }
                    personal = {
                        **request,
                        "recipe": {group: {writer: 1.0} for group in GROUPS},
                    }
                    target = shape_frame(np.asarray(row["ink_skeleton"]))
                    prior = shape_frame(cloud(saved[char][1], 56))
                    adapted = shape_frame(
                        cloud(curves_of(exhibit.render(personal)["glyphs"][0]), 56)
                    )
                    adaptation.append(
                        {
                            "writer": writer,
                            "character": char,
                            "generic_shape_chamfer": chamfer(cdist(prior, target)),
                            "personal_shape_chamfer": chamfer(cdist(adapted, target)),
                        }
                    )
                continue
            if row["review_pass"]:
                target = np.asarray(row["ink_skeleton"])
                before, after = saved[char]
                observations.append(
                    {
                        "writer": writer,
                        "character": char,
                        "phase25_shape_chamfer": chamfer(
                            cdist(shape_frame(cloud(before, 56)), shape_frame(target))
                        ),
                        "phase26_shape_chamfer": chamfer(
                            cdist(shape_frame(cloud(after, 56)), shape_frame(target))
                        ),
                        "phase24_estimate_shape_chamfer": chamfer(
                            cdist(
                                shape_frame(
                                    cloud([np.asarray(p) for p in row["curves"]], 56)
                                ),
                                shape_frame(target),
                            )
                        ),
                    }
                )
            annotation = notes.get(writer, {}).get(str(row["index"]))
            if not annotation:
                continue
            record = image_mark(mask, row, exhibit.gen, annotation)
            split = variant_of(char, exhibit.composer.glyphs)
            old = [np.asarray(x) for x in row["curves"]]
            ref = [s.cubics for s in exhibit.gen.glyphs[char].strokes]
            new, _ = exhibit.marks(old, ref, split, 1.0)
            observed = np.asarray(record["centers"])

            def score(paths, count=split[2], observed=observed):
                return np.linalg.norm(
                    np.array([cloud([c], 28).mean(0) for c in paths[count:]])
                    - observed,
                    axis=1,
                ).mean()

            accents.append(
                {
                    "writer": writer,
                    "character": char,
                    "previous_estimate": score(old),
                    "additional_prior": score(new),
                }
            )
    export_csv(study.output / "scan-comparison.csv", observations)
    export_csv(study.output / "mark-test.csv", accents)
    export_csv(study.output / "writer-adaptation.csv", adaptation)

    def summary(rows, identifiers):
        return (
            {
                "count": len(rows),
                **{
                    k: mean_or_none([float(v[k]) for v in rows])
                    for k in rows[0]
                    if k not in identifiers
                },
            }
            if rows
            else {"count": 0}
        )

    return {
        "independent_writer_and_character": summary(
            observations, {"writer", "character"}
        ),
        "audited_mark_transfer": summary(accents, {"writer", "character"}),
        "personal_heldout_characters": summary(adaptation, {"writer", "character"}),
    }


def join_figure(path, before, after, exhibit):
    examples = []
    for old, new in zip(before["glyphs"], after["glyphs"], strict=True):
        refs = exhibit.composer.glyphs[old["character"]].strokes
        local = zip(curves_of(old), curves_of(new), refs, strict=True)
        for j, (a, b, ref) in enumerate(local, 1):
            _, old_angles = eligible_seams(a, ref.cubics)
            _, new_angles = eligible_seams(b, ref.cubics)
            if not len(old_angles) or len(old_angles) != len(new_angles):
                continue
            i = int(np.argmax(old_angles - new_angles))
            ids, _ = eligible_seams(a, ref.cubics)
            if old_angles[i] >= 8 and old_angles[i] > new_angles[i]:
                examples.append(
                    (
                        float(old_angles[i] - new_angles[i]),
                        old["character"],
                        j,
                        a,
                        b,
                        int(ids[i]),
                        float(old_angles[i]),
                        float(new_angles[i]),
                    )
                )
    best = sorted(examples, key=lambda r: -r[0])[:3]
    root = svg_root(800, 282)
    root.append(xml("rect", width="800", height="282", fill="white"))
    for n, (_, char, index, a, b, i, first, second) in enumerate(best):
        x = 18 + n * 260
        name = xml(
            "text",
            x=str(x),
            y="28",
            fill="#000",
            **{"font-size": "16", "font-family": "Noto Sans CJK JP"},
        )
        name.text = f"{char}  第{index}画"
        root.append(name)
        pivot = a[i, 3]
        for row, (curve, value) in enumerate(((a, first), (b, second))):
            y = 44 + row * 111
            label = xml(
                "text",
                x=str(x),
                y=str(y + 14),
                fill="#000",
                **{"font-size": "13", "font-family": "sans-serif"},
            )
            label.text = f"Phase 2.{row + 5} · {value:.1f}°"
            preview = xml(
                "svg",
                x=str(x),
                y=str(y + 22),
                width="246",
                height="76",
                viewBox=f"{pivot[0] - 25} {pivot[1] - 8} 50 16",
                overflow="hidden",
            )
            clip_id = f"seam-{n}-{row}"
            clipping = xml("clipPath", id=clip_id, clipPathUnits="userSpaceOnUse")
            clipping.append(
                xml(
                    "rect",
                    x=str(pivot[0] - 25),
                    y=str(pivot[1] - 8),
                    width="50",
                    height="16",
                )
            )
            root.append(clipping)
            preview.append(
                xml(
                    "rect",
                    x=str(pivot[0] - 25),
                    y=str(pivot[1] - 8),
                    width="50",
                    height="16",
                    fill="#fff",
                    stroke="#ddd",
                    **{"stroke-width": ".2"},
                )
            )
            preview.append(
                xml(
                    "path",
                    d=path_data(curve),
                    **{"clip-path": f"url(#{clip_id})"},
                    fill="none",
                    stroke="#000",
                    **{"stroke-width": "1.1", "stroke-linecap": "round"},
                )
            )
            root.extend([label, preview])
    file = path / "joins-detail.svg"
    atomic_bytes(
        file, ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)
    )
    rasterize_svg(file, path / "joins-detail.png", dpi=144)


def scan_specials(study, exhibit):
    rows = defaultdict(list)
    for c in sorted(exhibit.gen.kana_chars):
        mark = variant_of(c, exhibit.composer.glyphs)
        if mark:
            script = category(c)
            rows[(mark[1], "iteration_mark" if script == "kanji" else script)].append(c)
    glyphs = ["".join(chars) for _, chars in sorted(rows.items())]
    glyphs.append("".join(sorted(SMALL & exhibit.gen.kana_chars.keys())) + "ー")
    request = {
        "text": "\n".join(glyphs),
        "seed": study.spec["seed"],
        "variation": 0.0,
        "columns": 26,
        "reflow": False,
    }
    a = exhibit.render(request, "legacy")
    b = exhibit.render(request)
    output = study.output / "examples" / "all-marks"
    for name, doc in (("phase25", a), ("phase26", b)):
        export(output, name, doc)
    comparison_sheet(output, "comparison", [("Phase 2.5", a), ("Phase 2.6", b)])
    metrics = document_measures(a, b, exhibit)
    for key in ("p25_kana_height_ratio", "p26_kana_height_ratio"):
        metrics.pop(key)
    write_json(
        study.output / "specials.json",
        {
            "source": "KanjiVG mark decomposition",
            "groups": {
                "/".join(key): len(chars) for key, chars in sorted(rows.items())
            },
            "metrics": metrics,
        },
    )


def evaluate(study, *, full=False):
    exhibit = Exhibition(study.studio, study.output, study.phase25, study.phase24)
    out = study.output / "examples"
    results = []
    for name in ("letter", "daily", "mixed", "marks", "long", "vertical"):
        folder = out / name
        p = {
            "text": study.spec["letter" if name == "vertical" else name],
            "seed": study.spec["seed"],
            "variation": 0.35,
            "direction": "vertical" if name == "vertical" else "horizontal",
        }
        a, t1 = exhibit.render(p, "legacy", details=True)
        b, t2 = exhibit.render(p, details=True)
        export(folder, "phase25", a)
        export(folder, "phase26", b)
        comparison_sheet(folder, "comparison", [("Phase 2.5", a), ("Phase 2.6", b)])
        if name == "letter":
            join_figure(out, a, b, exhibit)
        results.append(
            {
                "document": name,
                "p25_seconds": t1,
                "p26_seconds": t2,
                **document_measures(a, b, exhibit),
            }
        )
        print("document", name, flush=True)
    demo = "三日月を見上げて、ゆっくり歩きました。\nお手紙をありがとうございます。"
    titled = []
    for key, preset in exhibit.presets().items():
        doc = exhibit.render({"text": demo, "seed": study.spec["seed"]}, preset=key)
        export(out / "presets", key, doc)
        titled.append((preset["label"], doc))
    comparison_sheet(out / "presets", "comparison", titled)
    repeat = {}
    for tag, mode in (("phase25", "legacy"), ("phase26", "refined")):
        p = {
            "text": "感" * 24,
            "seed": study.spec["seed"],
            "columns": 12,
            "variation": 0.35,
        }
        doc = exhibit.render(p, mode)
        export(out / "repeat", tag, doc)
        samples = [shape_frame(cloud(curves_of(g), 28)) for g in doc["glyphs"]]
        repeat[tag] = {
            "count": len(samples),
            "mean_shape_variation": mean(
                [chamfer(cdist(x, y)) for x, y in combinations(samples, 2)]
            ),
        }
    write_json(study.output / "presets.json", exhibit.presets())
    scan_specials(study, exhibit)
    external = measure(study)
    output = {
        "passages": results,
        "repeat": repeat,
        "scans": evaluate_scans(study, exhibit),
        "external_layout_evaluation": external,
    }
    export_csv(study.output / "documents.csv", results)
    write_json(study.output / "report.json", output)
    if full:
        repertoire(study, exhibit)
