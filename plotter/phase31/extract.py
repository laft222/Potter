"""Replay the teacher pipeline and keep all measurements in an observed crop frame."""

from base64 import b64encode
from io import BytesIO
from itertools import combinations

import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

from ..geometry import CELL
from ..phase2.data import estimate
from ..phase12.curves import warp_glyph
from ..phase24.estimate import RESOLUTION, normalization, normalized_ink
from ..phase24.ocr import box_original
from ..phase27.corpus import frame
from ..phase27.shape import ink_refit
from ..raster import image_points
from ..stroke_metrics import pair_geometry
from .graph import Skeleton, correspondence, vectorize
from .metrics import (
    Target,
    affine,
    apply,
    cloud,
    difference,
    mask_scores,
    points,
    sample,
    shape,
)


def lists(paths):
    return [np.asarray(p).round(5).tolist() for p in paths]


def uri(image):
    data = BytesIO()
    image.save(data, "PNG")
    return "data:image/png;base64," + b64encode(data.getvalue()).decode()


def mask_image(mask):
    return Image.fromarray(np.where(mask, 0, 255).astype("uint8"))


def differences_image(gray, ink, generated):
    a = np.repeat((gray[..., None] * 0.68 + 255 * 0.32).astype("uint8"), 3, axis=2)
    a[ink & ~generated] = [5, 116, 169]
    a[generated & ~ink] = [205, 67, 42]
    return Image.fromarray(a)


def crossings(strokes):
    hits = []
    # Reuse geometric intersections only where the two visible extents overlap.
    for (i, a), (j, b) in combinations(enumerate(strokes, 1), 2):
        if len(a) < 2 or len(b) < 2:
            continue
        if np.any(a.max(0) < b.min(0)) or np.any(b.max(0) < a.min(0)):
            continue
        _, contacts, _ = pair_geometry(a, b)
        hits.extend(
            {"strokes": [i, j], "point": p.round(3).tolist()} for p in contacts[:12]
        )
    return hits[:200]


def legacy(page, box, glyph, trace=True):
    refs = [s.cubics for s in glyph.strokes]
    scale, origin = frame({"box": box, "reference": refs})
    to_working = affine(scale, origin)
    mask = normalized_ink(page.clean, box, refs)
    skeleton = skeletonize(mask)
    details, refit = ({}, {}) if trace else (None, None)
    fitted = estimate(glyph, mask, trace=details)
    curves = warp_glyph(glyph, fitted["global"], fitted["local"])
    teacher = ink_refit(curves, image_points(skeleton).round(4), trace=refit)
    return refs, mask, skeleton, to_working, fitted, curves, teacher, details, refit


def crop_rect(size, polygon):
    candidate = np.array(polygon)
    lower = np.maximum(np.floor(candidate.min(0) - 2).astype(int), 0)
    upper = np.minimum(np.ceil(candidate.max(0) + 2).astype(int), size)
    return [*map(int, lower), *map(int, upper)]


def case(study, page, index, source, category, glyph, edits=None):
    edits = edits or {}
    box = edits.get("box", source["box"])
    x0, y0, x1, y1 = box
    base = np.array([x0, y0])
    gray, raw = page.aligned_original(box)
    clean = page.clean[y0:y1, x0:x1]
    threshold = page.threshold["threshold"][y0:y1, x0:x1]
    skeleton = skeletonize(clean)
    graph = Skeleton.from_mask(skeleton)
    target = Target(raw, clean, skeleton, gray)
    polygon = box_original(box, page.analysis["preprocessing"])
    original_box = crop_rect(page.original_rgb.size, polygon)
    original_span = np.array(original_box[:2])
    ref = [s.cubics for s in glyph.strokes]
    row = {
        "id": f"{page.id}-{index}",
        "sample": f"jawild/{page.id}/{index}",
        "writer": page.source["writer"],
        "page": page.id,
        "line": source["line"],
        "character": glyph.character,
        "published_character": source["character"],
        "category": category,
        "source_sha256": page.source["sha256"],
        "license": "Apache-2.0",
        "box": box,
        "published_box": source["box"],
        "original_polygon": polygon,
        "original_box": original_box,
        "size": [x1 - x0, y1 - y0],
        "page_size": list(page.working.size),
        "original_size": list(page.original_rgb.size),
        "page_correction_deg": page.analysis["preprocessing"]["page_correction_deg"],
        "working_from_original": page.matrix.tolist(),
        "ocr": page.ocr_by_id.get(index),
        "recognition_state": page.ocr["state"],
        "segmentation_confidence": source["segmentation_confidence"],
        "edge_cut_fraction": page.crop_edge_fraction(box),
        "pixel_radius": target.radius,
        "reference_strokes": len(ref),
        "reference_ids": [s.id for s in glyph.strokes],
        "reference_types": [s.kind for s in glyph.strokes],
        "stages": {},
        "methods": {},
        "stage_metrics": {},
        "stroke_metrics": [],
        "layers": {
            "original": uri(page.original_rgb.crop(original_box)),
            "raw_aligned": uri(Image.fromarray(gray)),
            "corrected": uri(page.working.crop(box)),
            "threshold": uri(mask_image(threshold)),
            "clean": uri(mask_image(clean)),
            "skeleton": uri(mask_image(skeleton)),
        },
    }
    for name, mask in (("threshold", threshold), ("denoise", clean)):
        row["stage_metrics"][name] = {
            **{"ink_" + k: v for k, v in mask_scores(mask, raw).items()},
            **shape(points(mask)),
            "pixels": int(mask.sum()),
        }
    row["stage_metrics"]["paper_ink"] = {**shape(points(raw)), "pixels": int(raw.sum())}
    row["stage_metrics"]["native_skeleton"] = target.score(graph.branches())
    row["comparison_bones"] = {
        "paper_skeleton": points(skeletonize(raw)).tolist(),
        "native_skeleton": graph.points.tolist(),
        "normalized_skeleton": [],
    }
    row["removed_pixels"] = int((threshold & ~clean).sum())
    row["vertices"] = {
        "endpoints": graph.points[graph.degree == 1].tolist(),
        "junctions": graph.points[graph.degree >= 3].tolist(),
        "isolated": graph.points[graph.degree == 0].tolist(),
    }
    row["branches"] = [
        {"id": i, "points": p.tolist()} for i, p in enumerate(graph.branches(), 1)
    ]

    def local(points_group, matrix):
        return [apply(p, matrix) - base for p in points_group]

    def save_stage(name, polylines, *, curves=None, ids=None, metric=True):
        row["stages"][name] = {"lines": lists(polylines)}
        if curves is not None:
            row["stages"][name]["cubics"] = lists(curves)
        if ids is not None:
            row["stages"][name]["ids"] = ids
        if metric:
            row["stage_metrics"][name] = target.score(polylines)

    def save_method(name, curves, ids, routing, review="unreviewed"):
        polylines = sample(curves)
        score = target.score(polylines) if curves or name != "D" else None
        original = [apply(p + base, page.inverse) - original_span for p in polylines]
        row["methods"][name] = {
            "lines": lists(polylines),
            "cubics": lists(curves),
            "original_lines": lists(original),
            "original_cubics": lists(
                [apply(p + base, page.inverse) - original_span for p in curves]
            ),
            "ids": ids,
            "routing": routing,
            "review": review,
            "scores": score,
        }
        if curves:
            row["methods"][name]["crossings"] = crossings(polylines)
            row["layers"][f"difference_{name}"] = uri(
                differences_image(gray, raw, target.tube(polylines))
            )
        for sid, points_line in zip(ids, polylines, strict=True):
            row["stroke_metrics"].append(
                {
                    "method": name,
                    "stroke": sid,
                    "id_type": "graph_branch"
                    if name == "B"
                    else "kanjivg"
                    if name in {"A", "C"}
                    else "manual",
                    "length_px": float(
                        np.linalg.norm(np.diff(points_line, axis=0), axis=1).sum()
                    ),
                    **target.score([points_line], full=False),
                }
            )

    try:
        (
            refs,
            mask,
            normalized_skeleton,
            matrix,
            fitted,
            curves,
            teacher,
            trace,
            refit,
        ) = legacy(page, box, glyph)
    except ValueError as exc:
        row["a_error"] = str(exc)
        save_method("A", [], [], [])
    else:
        normalized_shape, normalized_left = normalization(box, refs)
        sx, sy = map(int, normalized_left)
        nx, ny = map(int, normalized_shape)
        normalized_crop = mask[sy : sy + ny, sx : sx + nx]
        inverse_mask = (
            np.asarray(
                mask_image(normalized_crop).resize(
                    (x1 - x0, y1 - y0), Image.Resampling.NEAREST
                )
            )
            == 0
        )
        local_matrix = matrix.copy()
        local_matrix[:2, 2] -= base
        original_from_cell = page.inverse @ matrix
        test_points = cloud(sample(teacher))
        check = apply(
            apply(test_points, original_from_cell), np.linalg.inv(original_from_cell)
        )
        axes = np.asarray(fitted["global"])[2:]
        row["normalization"] = {
            "resolution": RESOLUTION,
            "extent": normalized_shape.tolist(),
            "left": normalized_left.tolist(),
            "working_from_cell": matrix.tolist(),
            "original_from_cell": original_from_cell.tolist(),
            "roundtrip_max_cell": float(
                np.linalg.norm(check - test_points, axis=1).max()
            ),
            "ink_roundtrip": mask_scores(inverse_mask, clean),
            "px_per_cell": np.diag(matrix)[:2].tolist(),
            "registration_scale": (axes[:2] / CELL + 1).tolist(),
            "registration_shear": (axes[2:] / CELL).tolist(),
        }
        row["fit_confidence"] = fitted["confidence"]
        row["refit_accepted"] = refit["accepted"]
        row["refit_cost"] = [
            refit["before_skeleton_cost"],
            refit["candidate_skeleton_cost"],
        ]
        row["layers"].update(
            {
                "normalized": uri(mask_image(mask)),
                "normalized_skeleton": uri(mask_image(normalized_skeleton)),
                "inverse_mask": uri(mask_image(inverse_mask)),
            }
        )
        mapped_bones = apply(image_points(normalized_skeleton), local_matrix)
        row["comparison_bones"]["normalized_skeleton"] = mapped_bones.tolist()
        row["stage_metrics"]["normalized_skeleton"] = target.score(
            [p[None, :] for p in mapped_bones]
        )
        row["stage_metrics"]["normalized_skeleton"]["shift_from_native_100"] = (
            difference(mapped_bones, graph.points) * target.factor
            if len(graph.points)
            else None
        )
        ids = list(range(1, len(refs) + 1))
        for name, paths in (
            ("reference", sample(refs)),
            ("affine", trace["affine"]),
            ("matched", trace["matched_skeleton"]),
            ("centerline", trace["field"]),
        ):
            save_stage(name, local(paths, matrix), ids=ids, metric=name != "matched")
        cubics = local(curves, matrix)
        save_stage("bezier", local(trace["encoded"], matrix), curves=cubics, ids=ids)
        refit_curves = local(refit["candidate"], matrix)
        save_stage(
            "refit_candidate", sample(refit_curves), curves=refit_curves, ids=ids
        )
        row["matches"] = [
            {"stroke": i, "from": lists([a])[0], "to": lists([b])[0]}
            for i, a, b in zip(
                ids,
                local(trace["knots"], matrix),
                local(trace["matched_skeleton"], matrix),
                strict=True,
            )
        ]
        row["cell_curves"] = lists(teacher)
        row["cell_reference"] = lists(refs)
        save_method("A", local(teacher, matrix), ids, [])
        row["stage_metrics"]["A"] = row["methods"]["A"]["scores"].copy()
        row["stage_metrics"]["inverse_mask"] = {
            **{"ink_" + k: v for k, v in mask_scores(inverse_mask, raw).items()},
            **shape(points(inverse_mask)),
        }
        aligned = cloud(local(trace["affine"], matrix))
        for stage, strands in (
            ("paper_ink", [np.asarray(row["comparison_bones"]["paper_skeleton"])]),
            ("normalized_skeleton", [mapped_bones]),
            ("centerline", local(trace["field"], matrix)),
            ("bezier", local(trace["encoded"], matrix)),
            ("A", sample(local(teacher, matrix))),
        ):
            delta = difference(cloud(strands), aligned)
            row["stage_metrics"][stage]["to_aligned_reference_100"] = (
                delta * target.factor if delta is not None else None
            )
        # Score the inverse projection against the original pixel grid inside its observed ROI.
        ox0, oy0, ox1, oy1 = original_box
        yy, xx = np.indices((oy1 - oy0, ox1 - ox0))
        working = apply(
            np.stack((xx + ox0 + 0.5, yy + oy0 + 0.5), axis=-1), page.matrix
        )
        inside = np.all((working >= box[:2]) & (working < box[2:]), axis=2)
        paper = page.raw_clean[oy0:oy1, ox0:ox1] & inside
        paper_bone = skeletonize(paper)
        native = Target(paper, paper, paper_bone, page.original_gray[oy0:oy1, ox0:ox1])
        row["stage_metrics"]["inverse"] = native.score(
            [
                apply(p + base, page.inverse) - original_span
                for p in sample(local(teacher, matrix))
            ]
        )
        row["a_encoding_max_cell"] = float(trace["encoding_error"].max())
        for result, err, distances in zip(
            row["stroke_metrics"],
            trace["encoding_error"],
            trace["match_distances"],
            strict=True,
        ):
            result.update(
                {
                    "matched_mean_cell": float(distances.mean()),
                    "matched_p90_cell": float(np.quantile(distances, 0.9)),
                    "encoding_max_cell": float(err),
                }
            )
        if not edits and (archived := study.archived.get(row["sample"])):
            # The archive is used only to verify the replay.
            identical = all(
                a.shape == np.asarray(b).shape and np.allclose(a, b, rtol=0, atol=1e-9)
                for a, b in zip(teacher, archived["image_curves"], strict=True)
            )
            row["archive_reproduced"] = identical

    branches = graph.branches()
    save_method(
        "B", [vectorize(p) for p in branches], list(range(1, len(branches) + 1)), []
    )
    routes = correspondence(graph, ref, edits.get("matches", {}))
    save_method(
        "C",
        [vectorize(p) for _, p, _ in routes],
        [i for i, _, _ in routes],
        [{"stroke": i, **route} for i, _, route in routes],
    )
    manual = edits.get("strokes", [])
    save_method(
        "D",
        [vectorize(np.asarray(p)) for p in manual],
        list(range(1, len(manual) + 1)),
        [],
        "human_confirmed"
        if edits.get("confirmed")
        else "draft"
        if manual
        else "unreviewed",
    )
    row["matches_missing_C"] = sorted(
        set(range(1, len(ref) + 1)) - set(row["methods"]["C"]["ids"])
    )
    linked = row["ocr"]
    if not edits and linked and linked.get("ocr_box"):
        variations = []
        if linked["detected"] != glyph.character:
            try:
                variations.append(
                    ("ocr_label_only", box, page.glyph(study, linked["detected"]))
                )
            except ValueError:
                pass
        if linked["box_iou"] is not None and 0.15 <= linked["box_iou"] < 0.9999:
            variations.append(("ocr_box_only", linked["ocr_box"], glyph))
        for name, alternative_box, alternative_glyph in variations:
            try:
                _, _, _, m, _, _, paths, _, _ = legacy(
                    page, alternative_box, alternative_glyph, trace=False
                )
            except ValueError:
                continue
            save_stage(name, sample(local(paths, m)))
    return row
