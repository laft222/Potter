"""Publish auditable cases, observed-ink metrics and ranked comparison images."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from ..data import Reference, atomic_bytes, digest, read_json, write_json
from ..phase24.ocr import OCR_REVISION
from ..stroke_evaluate import export_csv
from .corpus import Page
from .extract import case
from .metrics import cloud, difference
from .visuals import distribution, montage, overlays, png, save_page


def summaries(rows, columns):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[c] for c in columns)].append(row)
    result = []
    for key, group in sorted(groups.items()):
        stats = {**dict(zip(columns, key, strict=True)), "n": len(group)}
        keys = {
            k
            for r in group
            for k, v in r.items()
            if k not in columns and k not in {"stroke"} and type(v) in (float, int)
        }
        for name in sorted(keys):
            data = [r[name] for r in group if r.get(name) is not None]
            stats[name + "_n"] = len(data)
            stats[name + "_mean"] = float(np.mean(data))
            stats[name + "_median"] = float(np.median(data))
            stats[name + "_p90"] = float(np.quantile(data, 0.9))
            stats[name + "_max"] = float(max(data))
        result.append(stats)
    return result


def ocr_summary(page):
    align = page.ocr["alignment"]
    if page.ocr["state"] != "measured":
        return {
            "page": page.id,
            "writer": page.source["writer"],
            "state": "unavailable",
        }
    counts = Counter(r["kind"] for r in align)
    denominator = sum(r["expected"] is not None for r in align)
    return {
        "page": page.id,
        "writer": page.source["writer"],
        "state": "measured",
        "expected_lines": len(page.analysis["lines"]),
        "detected_lines": len(page.ocr["lines"]),
        "matched_lines": page.ocr["matched_lines"],
        "expected_chars": denominator,
        **{
            name: counts[name]
            for name in ("match", "substitution", "deletion", "insertion")
        },
        "cer": sum(counts[x] for x in ("substitution", "deletion", "insertion"))
        / max(1, denominator),
    }


def pair_contrast(cases):
    groups = defaultdict(list)
    stage_ids = (
        "paper_skeleton",
        "native_skeleton",
        "normalized_skeleton",
        "affine",
        "centerline",
        "bezier",
        "A",
        "B",
        "C",
    )
    for row in cases:
        groups[row["character"]].append(row)
    result = []
    for char, group in sorted(groups.items()):
        if len({r["writer"] for r in group}) < 2:
            continue
        for a, b in combinations(group, 2):
            same = a["writer"] == b["writer"]
            for stage in stage_ids:
                if stage in ("A", "B", "C"):
                    paths = [r["methods"][stage]["lines"] for r in (a, b)]
                elif stage in (
                    "paper_skeleton",
                    "native_skeleton",
                    "normalized_skeleton",
                ):
                    paths = [[r["comparison_bones"][stage]] for r in (a, b)]
                else:
                    paths = [
                        r["stages"].get(stage, {}).get("lines", []) for r in (a, b)
                    ]
                clouds = [cloud([np.asarray(p) for p in ps if len(p)]) for ps in paths]
                if any(not len(p) for p in clouds):
                    continue
                aligned = [
                    (p - (p.min(0) + p.max(0)) / 2)
                    * 100
                    / max(np.ptp(p, axis=0).max(), 1)
                    for p in clouds
                ]
                result.append(
                    {
                        "stage": stage,
                        "character": char,
                        "first": a["sample"],
                        "second": b["sample"],
                        "writer": a["writer"],
                        "writer_b": b["writer"],
                        "same_writer": same,
                        "same_page": a["page"] == b["page"],
                        "chamfer_100": difference(*aligned),
                    }
                )
    return result


def evaluate(study):
    review = (
        Path(__file__).resolve().parents[1]
        / "phase29"
        / "resources"
        / "crop-review.json"
    )
    rejected = set(read_json(review)["rejected"])
    index, paper, ocr_rows, stage_rows, methods, strokes, frames, cases = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    with Reference(study.reference) as ref:
        for key in study.known_pages():
            page = Page(study, key)
            page_meta = ocr_summary(page)
            paper.append(page_meta)
            ocr_rows.extend(
                {"page": key, "writer": page.source["writer"], **x}
                for x in page.ocr["alignment"]
            )
            save_page(study.out, page)
            write_json(
                study.out / "pages" / key / "inspection.json",
                {
                    **page_meta,
                    "source_sha256": page.source["sha256"],
                    "original_size": list(page.original_rgb.size),
                    "working_size": list(page.working.size),
                    "preprocessing": page.analysis["preprocessing"],
                    "published_lines": page.analysis["lines"],
                    "published_regions": page.analysis["regions"],
                    "ocr": page.ocr,
                },
            )
            selected = page.selection(study, ref, rejected)
            for j, reg, category in selected:
                row = case(study, page, j, reg, category, ref.read(reg["character"]))
                common = {
                    k: row[k]
                    for k in (
                        "id",
                        "sample",
                        "page",
                        "writer",
                        "character",
                        "category",
                        "reference_strokes",
                    )
                }
                cases.append(
                    {
                        **{
                            k: row[k]
                            for k in (
                                "id",
                                "sample",
                                "page",
                                "writer",
                                "character",
                                "comparison_bones",
                            )
                        },
                        "methods": {
                            k: {"lines": v["lines"]}
                            for k, v in row["methods"].items()
                            if k in "ABC"
                        },
                        "stages": {
                            k: {"lines": v["lines"]} for k, v in row["stages"].items()
                        },
                    }
                )
                stages = {name: score for name, score in row["stage_metrics"].items()}
                for stage, score in stages.items():
                    stage_rows.append({**common, "stage": stage, **score})
                for name, entry in row["methods"].items():
                    methods.append(
                        {
                            **common,
                            "method": name,
                            "review": entry["review"],
                            "reconstructed_strokes": len(entry["ids"]),
                            "unmatched_reference_strokes": len(row["matches_missing_C"])
                            if name == "C"
                            else None,
                            "crossings": len(entry.get("crossings", [])),
                            **(entry["scores"] or {}),
                        }
                    )
                strokes.extend({**common, **r} for r in row["stroke_metrics"])
                scores = row["methods"]["A"]["scores"] or {}
                entry = {
                    **common,
                    "a_iou": scores.get("ink_iou"),
                    "a_missing": scores.get("ink_missing"),
                    "a_extra": scores.get("ink_extra"),
                    "edge_cut_fraction": row["edge_cut_fraction"],
                    "a_error": row.get("a_error"),
                    "archive_reproduced": row.get("archive_reproduced"),
                    "junctions": len(row["vertices"]["junctions"]),
                    "ocr_kind": (row["ocr"] or {}).get("kind"),
                    "ocr_box_iou": (row["ocr"] or {}).get("box_iou"),
                }
                index.append(entry)
                normalization = row.get("normalization")
                if normalization:
                    frames.append(
                        {
                            **common,
                            "roundtrip_max_cell": normalization["roundtrip_max_cell"],
                            "normalization_ink_iou": normalization["ink_roundtrip"][
                                "iou"
                            ],
                            "normalization_ink_missing": normalization["ink_roundtrip"][
                                "missing"
                            ],
                            "normalization_ink_extra": normalization["ink_roundtrip"][
                                "extra"
                            ],
                            "encoding_max_cell": row["a_encoding_max_cell"],
                            "native_skeleton_shift_100": stages["normalized_skeleton"][
                                "shift_from_native_100"
                            ],
                            "refit_accepted": row["refit_accepted"],
                            "removed_pixels": row["removed_pixels"],
                            "edge_cut_fraction": row["edge_cut_fraction"],
                        }
                    )
                atomic_bytes(
                    study.out / "cases" / f"{row['id']}.json",
                    json.dumps(
                        row, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                    ).encode(),
                )
            print(
                f"{key}: {len(selected)} cases, {page_meta.get('cer', 'unavailable')} OCR CER",
                flush=True,
            )
    index.sort(key=lambda row: (row["a_iou"] is not None, row["a_iou"] or 0, row["id"]))
    scored = [r for r in index if r["a_iou"] is not None]
    picks = [
        *scored[:4],
        *scored[-2:],
        max(scored, key=lambda r: r["reference_strokes"]),
        max(scored, key=lambda r: r["junctions"]),
    ]
    for category in ("kana", "prior_crop_rejection"):
        group = [r for r in scored if r["category"] == category]
        picks.extend(group[:1] + group[-1:] if group else [])
    by_id = {r["id"]: r for r in scored}
    for changed in ("ocr_label_only", "ocr_box_only"):
        variants = [r for r in stage_rows if r["stage"] == changed and r["id"] in by_id]
        if variants:
            worst = min(variants, key=lambda r: r["ink_iou"] - by_id[r["id"]]["a_iou"])
            picks.append(by_id[worst["id"]])
    exemplar = {r["id"]: r for r in picks}
    for case_id in exemplar:
        row = read_json(study.out / "cases" / f"{case_id}.json")
        atomic_bytes(
            study.out / "examples" / f"{row['id']}-stages.png", png(montage(row))
        )
        atomic_bytes(
            study.out / "examples" / f"{row['id']}-overlays.png", png(overlays(row))
        )
    tables = {
        "stages": stage_rows,
        "methods": methods,
        "strokes": strokes,
        "frames": frames,
        "failures": index,
        "ocr-pages": paper,
        "ocr-alignment": ocr_rows,
        "writer-contrast": pair_contrast(cases),
        "stage-summary": summaries(stage_rows, ("stage",)),
        "writer-stage-summary": summaries(stage_rows, ("writer", "stage")),
        "character-stage-summary": summaries(stage_rows, ("character", "stage")),
        "method-summary": summaries(methods, ("method",)),
        "category-method-summary": summaries(methods, ("category", "method")),
    }
    for name, rows in tables.items():
        export_csv(study.out / f"{name}.csv", rows)
    distribution(study.out, methods, stage_rows)
    report = {
        "schema": 1,
        "config_sha256": digest(study.path),
        "source_manifest_sha256": digest(study.source.out / "sources/manifest.json"),
        "reference_sha256": digest(study.reference),
        "source_dir": str(study.source.out),
        "ocr_revision": OCR_REVISION if study.spec["ocr"] else None,
        "pages": paper,
        "counts": dict(Counter(r["category"] for r in index)),
        "cases": index,
        "examples": list(exemplar),
        "manual_reviews": 0,
    }
    write_json(study.out / "report.json", report)
    write_json(study.out / "index.json", report)
