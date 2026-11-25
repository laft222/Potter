"""Compare frozen input rectangles with and without image-native reconstruction."""

import json
import re
import tomllib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import label
from skimage.morphology import skeletonize

from ..data import Reference, atomic_bytes, digest, read_json, write_json
from ..geometry import CELL
from ..phase24.estimate import RESOLUTION
from ..phase31.corpus import Page, Study
from ..phase31.extract import differences_image, legacy, lists, uri
from ..phase31.graph import Skeleton, vectorize
from ..phase31.metrics import Target, affine, apply, difference, points, sample, shape
from ..stroke_evaluate import export_csv
from .reconstruct import curve, length, native_geometry, original_crop
from .visuals import comparison


def load_inputs(root):
    """Frozen OCR adapter. Reconstruction can instead receive any character and box."""
    catalog = read_json(root / "index.json")["cases"]
    for row in catalog:
        key = row["id"]
        if not re.fullmatch(r"[0-9]+-(?:[0-9]+|i)-[0-9]+(?:-[0-9]+)?", key):
            raise ValueError("Invalid OCR region identifier")
        source = read_json(root / "cases" / f"{key}.json")
        observed = source["methods"]["B"]
        if observed["box"] and observed["char"]:
            yield {
                **{
                    k: row[k]
                    for k in (
                        "id",
                        "page",
                        "writer",
                        "fold",
                        "expected",
                        "prior_crop_rejection",
                    )
                },
                "character": observed["char"],
                "box": observed["box"],
                "quality": observed["quality"],
                "source_sha256": source["source_sha256"],
            }


def topology(skeleton):
    g = Skeleton.from_mask(skeleton)
    degree = g.degree
    n = int(label(skeleton, structure=np.ones((3, 3)))[1])
    return {
        "endpoints": int((degree == 1).sum()),
        "junction_pixels": int((degree >= 3).sum()),
        "components": n,
        "cycles": int(degree.sum() // 2 - len(degree) + n),
    }


def turning(paths):
    angles = []
    for path in paths:
        distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        if distances[-1] < 6:
            continue
        steps = np.arange(0, distances[-1] + 1e-6, 3)
        coordinates = np.column_stack(
            [np.interp(steps, distances, axis) for axis in path.T]
        )
        vectors = np.diff(coordinates, axis=0)
        heading = np.unwrap(np.arctan2(vectors[:, 1], vectors[:, 0]))
        angles.extend(abs(np.diff(heading)))
    return float(np.mean(angles)) if angles else None


def measure(
    target, paths, endpoints, reference_shape, reference_curvature, reference_topology
):
    paths = [p for p in paths if len(p)]
    score = target.score(paths)
    tube = target.tube(paths)
    recovered = topology(skeletonize(np.where(tube, 1, 0).astype(bool)))
    path_ends = np.array(
        [
            v
            for p in paths
            if length(p) > 0.5 and np.linalg.norm(p[0] - p[-1]) > 0.5
            for v in p[[0, -1]]
        ]
    ).reshape(-1, 2)
    curvature = turning(paths)
    return {
        **score,
        "paths": len(paths),
        "closed_paths": int(
            sum(
                len(p) > 3 and length(p) > 3 and np.linalg.norm(p[0] - p[-1]) < 0.5
                for p in paths
            )
        ),
        "path_endpoints": len(path_ends),
        "endpoint_chamfer_px": difference(path_ends, endpoints),
        "curvature_rad_per_3px": curvature,
        "curvature_error": abs(curvature - reference_curvature)
        if curvature is not None and reference_curvature is not None
        else None,
        "aspect_error": abs(score["log_aspect"] - reference_shape["log_aspect"])
        if score["log_aspect"] is not None and reference_shape["log_aspect"] is not None
        else None,
        **{f"raster_{k}": v for k, v in recovered.items()},
        **{f"delta_{k}": v - reference_topology[k] for k, v in recovered.items()},
    }, tube


def reconstruct(page, region, glyph, spec):
    box = region["box"]
    t = perf_counter()
    mask, matrix, original_box = original_crop(page, box)
    inverse = np.linalg.inv(matrix)
    graph, radii, removed, variants = native_geometry(mask, spec, glyph, inverse)
    native_time = perf_counter() - t
    size = np.asarray(box[2:]) - box[:2]
    to_cell = affine([100 / max(size)] * 2, 54.5 - 50 * size / max(size))
    gray, ink = page.aligned_original(box)
    x, y, r, b = box
    clean = page.clean[y:b, x:r]
    paper_skeleton = skeletonize(ink)
    target = Target(ink, clean, paper_skeleton, gray)
    paper_graph = Skeleton.from_mask(paper_skeleton)
    raw_paths = paper_graph.branches()
    ends = paper_graph.points[paper_graph.degree == 1]
    context = (ends, shape(points(ink)), turning(raw_paths), topology(paper_skeleton))
    edge = page.crop_edge_fraction(box)
    result = {
        **region,
        "size": size.tolist(),
        "original_box": original_box,
        "working_from_native": matrix.tolist(),
        "cell_from_working_crop": to_cell.tolist(),
        "edge_contact": edge,
        "high": region["quality"] >= spec["confidence"]
        and edge <= spec["max_edge_contact"]
        and bool(graph.edges),
        "label_disagreement": region["expected"] != region["character"]
        if region["expected"] is not None
        else None,
        "prior_crop_rejection": region["prior_crop_rejection"],
        "paper_topology": context[-1],
        "native_seconds": native_time,
        "branches": lists([apply(p, matrix) for p in graph.branches()]),
        "junctions": apply(graph.points[graph.degree >= 3], matrix).tolist(),
        "radii_px": radii.round(3).tolist(),
        "graph_points": graph.points.tolist(),
        "removed": sorted(i + 1 for i in removed),
        "layers": {
            "aligned": uri(Image.fromarray(gray)),
            "native": uri(page.original_rgb.crop(original_box)),
        },
        "methods": {},
        "stages": {},
    }

    def add(name, paths, curves, sequences, junctions, fallback, seconds):
        score, tube = measure(target, paths, *context)
        result["methods"][name] = {
            "lines": lists(paths),
            "cell_cubics": lists([apply(p, to_cell) for p in curves]),
            "routes": sequences,
            "junction_decisions": junctions,
            "order": "template_prior" if name == "A" else "unresolved",
            "direction": "unresolved",
            "fallback_segments": fallback,
            "seconds": seconds,
            "scores": score,
            "difference": uri(differences_image(gray, ink, tube)),
        }

    result["stages"]["native_graph"], _ = measure(
        target, [apply(p, matrix) for p in graph.branches()], *context
    )
    result["normalized_skeleton"] = []
    if glyph:
        started = perf_counter()
        try:
            _, _, skeleton, a_frame, _, _, a_curves, _, _ = legacy(
                page, box, glyph, trace=False
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            result["a_error"] = str(exc)
        else:
            a_frame[:2, 2] -= box[:2]
            bone = points(skeleton) * (CELL / RESOLUTION)
            result["normalized_skeleton"] = apply(bone, a_frame).round(4).tolist()
            result["stages"]["normalized_graph"], _ = measure(
                target,
                [
                    apply(p * (CELL / RESOLUTION), a_frame)
                    for p in Skeleton.from_mask(skeleton).branches()
                ],
                *context,
            )
            a_curves = [apply(p, a_frame) for p in a_curves]
            add("A", sample(a_curves), a_curves, [], [], 0, perf_counter() - started)
    fallback = 0
    encoded = {}
    for name, (routes, joins) in variants.items():
        started = perf_counter()
        curves, source, codes = [], [], []
        fallback = 0
        for path, ids in routes:
            source.append(apply(path, matrix))
            codes.append(ids)
            key = tuple(ids)
            if name == "B":
                fitted, rejected = vectorize(path), 0
            else:
                if key not in encoded:
                    encoded[key] = curve(path, mask, spec["curve_error_px"])
                fitted, rejected = encoded[key]
            curves.append(apply(fitted, matrix))
            fallback += rejected
        for decision in joins:
            decision["point"] = apply(decision["point"], matrix).tolist()
        seconds = perf_counter() - started
        result["stages"][f"{name}_before_curve"], _ = measure(target, source, *context)
        add(name, sample(curves), curves, codes, joins, fallback, seconds)
    return result


def process_page(job):
    config, spec, regions, output = job
    audit = Study(config)
    page = Page(audit, regions[0]["page"], recognition=False)
    options = []
    with Reference(audit.reference) as ref:
        for region in regions:
            if region["source_sha256"] != page.source["sha256"]:
                raise ValueError("OCR rectangle belongs to a different source image")
            glyph = (
                ref.read(region["character"]) if ref.has(region["character"]) else None
            )
            result = reconstruct(page, region, glyph, spec)
            encoded = json.dumps(
                result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
            atomic_bytes(output / "cases" / (region["id"] + ".json"), encoded.encode())
            options.append(
                {
                    **{
                        k: result[k]
                        for k in (
                            *region,
                            "high",
                            "edge_contact",
                            "label_disagreement",
                            "native_seconds",
                        )
                    },
                    "available": list(result["methods"]),
                    "pruned": len(result["removed"]),
                    "metrics": {
                        m: {
                            **d["scores"],
                            "seconds": d["seconds"],
                            "fallback": d["fallback_segments"],
                        }
                        for m, d in result["methods"].items()
                    },
                    "stages": result["stages"],
                }
            )
    print(page.id, len(options), flush=True)
    return options


def summarize(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[f] for f in fields)].append(row)
    numeric = (
        "ink_iou",
        "ink_missing",
        "outside_raw",
        "ink_extra",
        "endpoint_chamfer_px",
        "curvature_error",
        "aspect_error",
        "delta_endpoints",
        "delta_cycles",
        "delta_components",
        "delta_junction_pixels",
        "paths",
        "closed_paths",
        "path_endpoints",
        "seconds",
        "fallback",
        "native_seconds",
    )
    for keys, items in sorted(groups.items()):
        yield {
            **dict(zip(fields, keys, strict=True)),
            "n": len(items),
            **{
                name: mean(values)
                if (values := [r[name] for r in items if r.get(name) is not None])
                else None
                for name in numeric
            },
        }


def writer_variation(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["high"] and row["label_disagreement"] is False:
            groups[row["character"]].append(row)
    distances = defaultdict(list)
    for character, samples in groups.items():
        for a, b in combinations(samples, 2):
            for method in ["paper", *sorted(set(a["available"]) & set(b["available"]))]:
                xa = (
                    a["stages"]["native_graph"]
                    if method == "paper"
                    else a["metrics"][method]
                )
                xb = (
                    b["stages"]["native_graph"]
                    if method == "paper"
                    else b["metrics"][method]
                )
                keys = ["log_aspect", "curvature_rad_per_3px"]
                if any(x.get(k) is None for x in (xa, xb) for k in keys):
                    continue
                group = "within" if a["writer"] == b["writer"] else "between"
                distances[character, method, group].append(
                    tuple(abs(xa[key] - xb[key]) for key in keys)
                )
    return [
        {
            "character": c,
            "method": m,
            "pair": g,
            "n": len(v),
            "log_aspect_distance": mean(p[0] for p in v),
            "curvature_distance": mean(p[1] for p in v),
        }
        for (c, m, g), v in sorted(distances.items())
    ]


def run(config, workers):
    config = config.resolve()
    spec = tomllib.loads(config.read_text())["study"]
    source = (config.parent / spec["input"]).resolve()
    output = (config.parent / spec["output"]).resolve()
    runs = (config.parent / "runs").resolve()
    if (
        output in (source, *source.parents)
        or source in output.parents
        or any(
            p.parent == runs and p.name != "phase3.3" for p in (output, *output.parents)
        )
    ):
        raise ValueError("Use a separate Phase 3.3 output directory")
    grouped = defaultdict(list)
    started = perf_counter()
    for region in load_inputs(source):
        grouped[region["page"]].append(region)
    jobs = [
        (config.parent / spec["audit"], spec, grouped[key], output)
        for key in sorted(grouped)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        catalog = [item for group in pool.map(process_page, jobs) for item in group]
    rows, stages = [], []
    for item in catalog:
        prefix = {
            k: item[k]
            for k in (
                "id",
                "character",
                "writer",
                "fold",
                "high",
                "label_disagreement",
                "edge_contact",
                "prior_crop_rejection",
                "native_seconds",
            )
        }
        for cohort in [
            "all",
            *(["high"] if item["high"] else []),
            *(["paired"] if "A" in item["available"] else []),
            *(["paired_high"] if item["high"] and "A" in item["available"] else []),
        ]:
            rows.extend(
                {**prefix, "cohort": cohort, "method": m, **v}
                for m, v in item["metrics"].items()
            )
            stages.extend(
                {**prefix, "cohort": cohort, "method": m, **v}
                for m, v in item["stages"].items()
            )
    export_csv(output / "regions.csv", rows)
    export_csv(output / "stages.csv", stages)
    for name, fields in [
        ("summary", ("cohort", "method")),
        ("characters", ("cohort", "method", "character")),
        ("writers", ("cohort", "method", "writer")),
        ("folds", ("fold", "cohort", "method")),
    ]:
        export_csv(output / f"{name}.csv", list(summarize(rows, fields)))
    export_csv(
        output / "stage-summary.csv", list(summarize(stages, ("cohort", "method")))
    )
    export_csv(output / "writer-variation.csv", writer_variation(catalog))
    paired = [r for r in catalog if "A" in r["available"]]
    delta = lambda r: r["metrics"]["D"]["ink_iou"] - r["metrics"]["A"]["ink_iou"]
    high_label_agrees = [
        r
        for r in paired
        if r["high"]
        and r["label_disagreement"] is False
        and not r["prior_crop_rejection"]
    ]
    examples = list(
        dict.fromkeys(
            r["id"]
            for r in [
                max(paired, key=delta),
                min(paired, key=delta),
                max(paired, key=lambda x: x["pruned"]),
                *(
                    [
                        max(high_label_agrees, key=delta),
                        min(high_label_agrees, key=delta),
                    ]
                    if high_label_agrees
                    else []
                ),
                *[
                    r
                    for r in catalog
                    if r["id"] in {"63-4-5", "43-2-26", "22-1-11", "34-0-18"}
                ],
            ]
        )
    )
    for key in examples:
        comparison(output, read_json(output / "cases" / f"{key}.json"))
    write_json(
        output / "index.json",
        {
            "input_sha256": digest(source / "index.json"),
            "config_sha256": digest(config),
            "n": len(catalog),
            "high": sum(r["high"] for r in catalog),
            "seconds": perf_counter() - started,
            "examples": examples,
            "cases": [
                {
                    k: r[k]
                    for k in (
                        "id",
                        "character",
                        "writer",
                        "high",
                        "label_disagreement",
                        "prior_crop_rejection",
                    )
                }
                | {
                    "a": r["metrics"].get("A", {}).get("ink_iou"),
                    "d": r["metrics"]["D"]["ink_iou"],
                }
                for r in catalog
            ],
        },
    )
