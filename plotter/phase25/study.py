"""Fit source-traceable writer spacing and mark profiles, and compare unchanged baselines."""

import tomllib
from pathlib import Path

import numpy as np
from PIL import Image

from ..data import digest, read_json, write_json
from ..phase22.service import Studio
from ..phase24.ocr import ink
from ..stroke_evaluate import export_csv
from .common import cloud, variant_of
from .layout import calibrated_gap, fit_gap, page_observations, predict_gap
from .marks import apply_marks, image_mark, learned_marks

DEFAULT = Path("phase25.toml")
BANNED = {
    "smoke",
    "ballpoint",
    "phase1",
    "phase1.1",
    "phase1.2",
    "phase1.3",
    "phase1.4",
    "phase2",
    "phase2.1",
    "phase2.2",
    "phase2.3",
    "phase2.4",
}


class Study:
    def __init__(self, params=DEFAULT, output=None):
        self.file = Path(params).resolve()
        self.base = self.file.parent
        self.setup = tomllib.loads(self.file.read_text())["study"]
        self.output = (
            Path(output).resolve() if output else self.base / self.setup["output"]
        )
        old = self.base / self.setup["phase24"]
        if (
            self.output == old
            or old in self.output.parents
            or self.output.name == "runs"
            or any(
                p.parent.name == "runs" and p.name in BANNED
                for p in (self.output, *self.output.parents)
            )
        ):
            raise ValueError("Choose a separate Phase 2.5 output directory")
        self.previous = old

    def studio(self):
        return Studio(self.base / self.setup["phase21"], self.output)


def train(study):
    gen = study.studio().generator("klee")
    by_writer = {}
    samples = []
    annotation_file = study.base / study.setup["mark_annotations"]
    annotations = read_json(annotation_file)
    write_json(study.output / "mark-annotations.json", annotations)
    for page_folder in sorted((study.previous / "pages").iterdir()):
        if not (page_folder / "ocr.json").is_file():
            continue
        page = read_json(page_folder / "ocr.json")
        rows = read_json(page_folder / "strokes.json")
        if page["orientation"] != "horizontal":
            continue
        with Image.open(page_folder / "working.png") as image:
            mask = ink(image)
        writer = page_folder.name
        values = page_observations(mask, page, rows)
        provenance = page["source"]
        for row in rows:
            annotation = annotations["pages"].get(writer, {}).get(str(row["index"]))
            result = image_mark(mask, row, gen, annotation)
            if result:
                samples.append(
                    {
                        **result,
                        "writer": writer,
                        "phase24_confidence": row.get("confidence"),
                        "phase24_state": row["state"],
                        "bounds_original": row["original_polygon"],
                        "ocr_token_present": row["character"] in page["raw_text"],
                        "phase24_box": row["box"],
                        "phase24_curves": row["curves"],
                    }
                )
        by_writer[writer] = {
            **values,
            "source": {
                k: provenance[k]
                for k in ("source", "license", "image_sha256", "writer_id")
            },
            "ocr_sha256": digest(page_folder / "ocr.json"),
            "strokes_sha256": digest(page_folder / "strokes.json"),
        }
    index = {
        "kind": "plotter_25_writer_profiles",
        "version": 1,
        "config": digest(study.file),
        "writers": {},
        "seed": study.setup["seed"],
        "mark_annotations_sha256": digest(annotation_file),
    }
    for writer in study.setup["writers"]:
        src = by_writer[writer]
        n = read_json(study.previous / "report.json")["settings"]["budgets"][-1]
        profile = Path("profiles") / f"{writer}-{n}.json"
        other = [r for key, s in by_writer.items() if key != writer for r in s["pairs"]]
        model = calibrated_gap(other, src["pairs"])
        own = [r for r in samples if r["writer"] == writer]
        marks = learned_marks(own)
        pool = learned_marks(samples)
        for kind, value in marks.items():
            if not value["count"]:
                marks[kind] = {
                    **pool[kind],
                    "own_count": 0,
                    "source": "cross_writer"
                    if pool[kind]["count"]
                    else "neutral reference",
                }
            else:
                value.update({"own_count": value["count"], "source": "writer"})
        index["writers"][writer] = {
            "phase24_profile": str(profile),
            "phase24_sha256": digest(study.previous / profile),
            "source": src["source"],
            "license_scope": "noncommercial research",
        }
        write_json(
            study.output / "profiles" / (writer + ".json"),
            {
                "source": src["source"],
                "gap_model": model,
                "layout": src["measurements"],
                "marks": marks,
                "layout_source_hashes": {
                    "ocr": src["ocr_sha256"],
                    "strokes": src["strokes_sha256"],
                },
            },
        )
        index["writers"][writer]["phase25_sha256"] = digest(
            study.output / "profiles" / (writer + ".json")
        )
    write_json(study.output / "profiles" / "index.json", index)
    write_json(study.output / "layout-observations.json", by_writer)
    write_json(study.output / "mark-observations.json", samples)
    assess(study, gen, by_writer, samples)


def assess(study, gen, writers, samples):
    gap_rows = []
    for writer, info in writers.items():
        learn = [
            r for source, s in writers.items() if source != writer for r in s["pairs"]
        ]
        coeff = fit_gap(learn, 8.0)
        calibrated = calibrated_gap(learn)
        fixed = np.median([r["gap"] for r in learn])
        # Compare a single gap and the learned pair-dependent target, without seeing the writer.
        for row in info["pairs"]:
            p = predict_gap(coeff, row["c1"], row["c2"], row["widths"])
            deployed = predict_gap(calibrated, row["c1"], row["c2"], row["widths"])
            gap_rows.append(
                {
                    "writer": writer,
                    "first": row["c1"],
                    "second": row["c2"],
                    "observed": row["gap"],
                    "constant_prediction": float(fixed),
                    "context_prediction": p,
                    "calibrated_prediction": deployed,
                    "absolute_calibrated_error": abs(deployed - row["gap"]),
                    "absolute_constant_error": abs(fixed - row["gap"]),
                    "absolute_context_error": abs(p - row["gap"]),
                }
            )
    held = "で"
    compare = []
    for row in samples:
        c = row["character"]
        if c != held or row["status"] != "accepted":
            continue
        trained = [r for r in samples if r["writer"] != row["writer"]]
        estimate = learned_marks(trained, exclude=(held,))[row["kind"]]
        delta = estimate["delta"]
        if delta is None:
            continue
        split = variant_of(c, gen.glyphs)
        ref = [s.cubics for s in gen.glyphs[c].strokes]
        old = [np.asarray(x) for x in row["phase24_curves"]]
        neutral = apply_marks(old, ref, split, None, 1.0, False)
        transferred = apply_marks(
            old,
            ref,
            split,
            np.array(delta),
            estimate["count"] / (estimate["count"] + 5),
            False,
        )

        observed = np.asarray(row["centers"])

        def loss(paths, count=split[2], observed=observed):
            centers = np.array([cloud([p]).mean(0) for p in paths[count:]])
            return float(np.linalg.norm(centers - observed, axis=1).mean())

        compare.append(
            {
                "writer": row["writer"],
                "character": c,
                "phase24_center_error": loss(old),
                "anchored_reference_center_error": loss(neutral),
                "transferred_mark_center_error": loss(transferred),
            }
        )
    export_csv(study.output / "gap-accuracy.csv", gap_rows)
    export_csv(study.output / "dakuten-transfer.csv", compare)

    def mean(rows, key):
        return float(np.mean([r[key] for r in rows])) if rows else None

    stats = {
        "gap_pairs": len(gap_rows),
        "constant_mae": mean(gap_rows, "absolute_constant_error"),
        "context_mae": mean(gap_rows, "absolute_context_error"),
        "calibrated_mae": mean(gap_rows, "absolute_calibrated_error"),
        "accepted_detached_marks": {
            k: sum(r["kind"] == k and r["status"] == "accepted" for r in samples)
            for k in ("dakuten", "handakuten")
        },
        "de_phase24_accepted": sum(
            r["character"] == held and r["phase24_state"] == "accepted" for r in samples
        ),
        "de_ocr_token_present": sum(
            r["character"] == held and r["ocr_token_present"] for r in samples
        ),
        "de_glyphs": sum(r["character"] == held for r in samples),
        "de_own_writer_and_character_held_out": len(compare),
        **{
            k: mean(compare, k)
            for k in (
                "phase24_center_error",
                "anchored_reference_center_error",
                "transferred_mark_center_error",
            )
        },
    }
    write_json(study.output / "training-summary.json", stats)
