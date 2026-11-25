"""Fit seam, punctuation spacing and kana mark priors from filtered scans."""

from collections import defaultdict

import numpy as np
from PIL import Image

from ..data import digest, read_json, write_json
from ..geometry import arc_samples
from ..phase24.model import StyleEngine
from ..phase24.ocr import ink
from ..phase25.common import category
from ..phase25.layout import calibrated_gap, median, page_observations
from ..phase25.marks import image_mark, learned_marks
from .geometry import eligible_seams


def gap_kind(a, b):
    if a in "「『(" or b in "、。・：:！？!?」』)":
        return "punctuation"
    if category(a) == "small" or category(b) == "small":
        return "small"
    if category(a) == category(b):
        return "same_script"
    return "between_scripts"


def observed_gaps(observations):
    grouped = defaultdict(list)
    for row in observations:
        grouped[gap_kind(row["c1"], row["c2"])].append(row["gap"])
    global_median = median([r["gap"] for r in observations], 35.0)
    return {
        k: {
            "count": len(v),
            "median": median(v),
            "relative": float(
                np.clip(
                    (median(v) - global_median) * len(v) / (len(v) + 20), -13.0, 13.0
                )
            ),
        }
        for k, v in grouped.items()
    }


def train(study):
    manifest = read_json(study.output / "sources" / "manifest.json")
    notes_path = study.base / study.spec["mark_annotations"]
    notes = read_json(notes_path)["pages"]
    gen = study.studio.generator("klee")
    support = {}
    marks = []
    gaps = []
    bends = defaultdict(list)
    rows_by_source = {}
    holdout = set(study.spec["holdout_chars"])
    for writer, attributes in manifest["images"].items():
        folder = study.output / "pages" / writer
        if not (folder / "strokes.json").is_file():
            continue
        info = read_json(folder / "ocr.json")
        rows = read_json(folder / "strokes.json")
        good = [r for r in rows if r["review_pass"]]
        rows_by_source[writer] = {
            "role": attributes["role"],
            "accepted": len(good),
            "ocr_edit_distance": info["raw_edit_distance_to_prompt"],
            "sha256": digest(folder / "strokes.json"),
        }
        if attributes["role"] != "fit":
            continue
        with Image.open(folder / "working.png") as img:
            mask = ink(img)
        reviewed = [
            r
            if r["review_pass"] or (r["character"] in "、。" and r["ocr_agrees"])
            else {**r, "state": "excluded"}
            for r in rows
        ]
        layout = page_observations(mask, info, reviewed)
        gaps.extend(layout["pairs"])
        chosen = []
        for row in rows:
            char = row["character"]
            if char in holdout:
                continue
            annotation = notes.get(writer, {}).get(str(row["index"]))
            if annotation or row["review_pass"]:
                mark = image_mark(mask, row, gen, annotation)
                if (
                    mark
                    and mark["status"] == "accepted"
                    and (annotation or max(mark["anchor_distances"]) <= 13)
                ):
                    marks.append({**mark, "writer": writer})
        for row in good:
            char = row["character"]
            if char in holdout:
                continue
            chosen.append({**row, "page": 0})
            for curve, ref in zip(row["curves"], row["reference"], strict=True):
                _, angle = eligible_seams(np.asarray(curve), np.asarray(ref))
                bends[category(char)].extend(angle.tolist())
        if len({r["character"] for r in chosen}) >= 10:
            support[writer] = (info, chosen, layout, attributes)
    if not good_support(bends, support, gaps):
        raise ValueError(
            "Additional scans have insufficient aligned handwriting for training"
        )
    styles = {}
    local_marks = learned_marks(marks)
    picked = sorted(support, key=lambda k: (-len(support[k][1]), k))[:6]
    engine = StyleEngine(gen)
    for writer in picked:
        info, rows, layout, source = support[writer]
        learn = engine.train(rows, [info], info["source"], study.spec["seed"])
        local = learned_marks([r for r in marks if r["writer"] == writer])
        for k, p in local.items():
            p.update({"source": "writer"})
            if not p["count"]:
                local[k] = {
                    **local_marks[k],
                    "source": "cross_writer"
                    if local_marks[k]["count"]
                    else "neutral reference",
                }
        style = {
            "source": {**info["source"], "image_sha256": source["sha256"]},
            "gap_model": calibrated_gap(gaps, layout["pairs"]),
            "layout": layout["measurements"],
            "marks": local,
            "learned": learn,
        }
        path = study.output / "profiles" / f"{writer}.json"
        write_json(path, style)
        styles[writer] = {
            "source": style["source"],
            "profile_sha256": digest(path),
            "characters": learn["trained_characters"],
            "static_heading_deg": float(
                np.degrees(np.arctan(learn["mean_geometry"]["global"][5] / 109))
            ),
            **observed_shapes(rows),
        }
    model = {
        "schema": 1,
        "baseline_sha256": gen.model_hash,
        "fit_chars_excluded": sorted(holdout),
        "seed": study.spec["seed"],
        "annotations_sha256": digest(notes_path),
        "corpus_sha256": digest(study.output / "sources" / "manifest.json"),
        "license_scope": "CC BY-NC 4.0",
        "writers": rows_by_source,
        "profiles": styles,
        "seams": {
            k: {
                "count": len(v),
                "threshold_deg": float(np.clip(np.quantile(v, 0.70), 5.0, 14.0)),
            }
            for k, v in bends.items()
            if v
        },
        "gap_pairs": len(gaps),
        "gaps": observed_gaps(gaps),
        "marks": local_marks,
    }
    write_json(study.output / "model.json", model)
    write_json(study.output / "mark-training.json", marks)


def good_support(bends, support, gaps):
    return bool(bends and len(support) >= 2 and len(gaps) >= 20)


def observed_shapes(rows):
    values = defaultdict(list)
    for r in rows:
        for a, b in zip(r["curves"], r["reference"], strict=True):
            original, reference = (
                arc_samples(np.asarray(curve), 32) for curve in (a, b)
            )
            chord = np.linalg.norm(reference[-1] - reference[0])
            if chord < 8 or np.linalg.norm(original[-1] - original[0]) < 8:
                continue

            def tortuosity(points):
                return np.linalg.norm(
                    np.diff(points, axis=0), axis=1
                ).sum() / np.linalg.norm(points[-1] - points[0])

            source = tortuosity(reference)
            kind = "straight" if source < 1.10 else "curved"
            values[kind].append(tortuosity(original) / source)
    return {
        f"observed_{kind}_arc_ratio": median(vals, 1.0)
        for kind in ("curved", "straight")
        for vals in (values[kind],)
    }
