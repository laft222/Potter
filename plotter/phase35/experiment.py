"""Run the same-writer geometry ladder without fitting transforms to evaluation output."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..data import atomic_bytes, read_json, write_json
from ..phase2.data import read_pack
from ..phase12.curves import new_quality_issues, quality_signature
from ..phase23.geometry import polyline
from ..phase24.model import StyleEngine, family
from ..phase27.corpus import frame
from ..phase30.corpus import Catalog, Study
from ..phase31.graph import vectorize
from ..phase31.metrics import apply, sample
from ..phase33.reconstruct import native_geometry, original_crop
from ..phase34.lines import line_errors, place
from ..phase34.source import fetch_support, validate_split
from ..phase34.teacher import OPTIONS, calibrate, load_page
from ..stroke_evaluate import export_csv
from .metrics import evaluate
from .model import StrokeField, component_groups, samples

METHODS = (
    "canonical",
    "teacher",
    "native",
    "style",
    "unguarded",
    "layout_guard",
    "field",
    "components",
    "hierarchical",
    "hybrid",
    "identity",
    "selected",
)
TEXT = "電荷分布を再計算する。"


class Experiment:
    def __init__(self, root):
        self.root = root
        self.out = root / "runs/generation-geometry"
        self.old = root / "runs/phase2.9"
        self.source = Study(root / "phase30.toml")
        self.support = read_pack(self.old / "support.json.gz")
        self.query = read_pack(self.source.out / "query.json.gz")
        held = self.query["validation"] + self.query["test"]
        validate_split(self.support, held)
        self.assets = fetch_support(
            self.support,
            self.old / "extra/sources/manifest.json",
            root / "runs/teacher-retraining",
        )
        self.assets |= {
            r["source_page"]: self.source.out / "sources" / f"{r['source_page']}.jpg"
            for r in held
        }
        self.gen = Catalog(
            root / self.source.spec["reference"],
            sorted({r["character"] for r in self.support + held} | set(TEXT)),
        )
        self.engine = StyleEngine(self.gen)
        self.phase34 = read_json(
            root / "docs/teacher-retraining-results/generation-profile.json"
        )
        self.predictions = {}
        group = defaultdict(list)
        for r in self.support + held:
            group[r["source_page"]].append(max(np.asarray(r["box"][2:]) - r["box"][:2]))
        self.scale = {p: 80 / float(np.median(v)) for p, v in group.items()}
        self.page = lru_cache(maxsize=2)(lambda page: load_page(self.assets[page]))

    def space(self, r):
        origin = np.asarray(r["box"]).reshape(2, 2).mean(0)
        scale = self.scale[r["source_page"]]
        return origin, scale

    def canonical(self, char):
        return [p - 54.5 for p in self.gen.canonical(char)[0]]

    def teacher(self, r):
        factor, offset = frame(r)
        center, scale = self.space(r)
        return [
            (np.asarray(p) * factor + offset - center) * scale
            for p in r["image_curves"]
        ]

    def item(self, r, materialize=False):
        char = r["character"]
        glyph = self.gen.glyphs[char]
        canonical = self.canonical(char)
        teacher = self.teacher(r)
        origin, scale = self.space(r)
        ink = (np.asarray(r["page_ink_skeleton"]) - origin) * scale
        if not materialize:
            return glyph, canonical, teacher, ink
        page = self.page(r["source_page"])
        mask, matrix, _ = original_crop(page, r["box"])
        graph, *_ = native_geometry(mask, OPTIONS, None, np.linalg.inv(matrix))
        local_origin = origin - np.asarray(r["box"][:2])
        paths = [
            (apply(vectorize(p), matrix) - local_origin) * scale
            for p in graph.branches()
        ]
        return glyph, canonical, teacher, ink, paths

    def fit(self, rows):
        examples = [
            (
                self.gen.glyphs[r["character"]],
                self.canonical(r["character"]),
                self.teacher(r),
                r["confidence"],
            )
            for r in rows
        ]
        return {
            "style": self.engine.train(
                rows, [], {"writer_id": rows[0]["writer"]}, include_native=False
            ),
            "field": StrokeField.fit(examples, components=False),
            "components": StrokeField.fit(examples),
            "hierarchical": StrokeField.fit(examples, hierarchy=True),
            "identity": StrokeField.fit(examples, identity=True),
        }

    def templates(self, rows):
        return {
            tag
            for r in rows
            for tags in component_groups(self.gen.glyphs[r["character"]])
            for _, tag in tags
        }

    def earlier(self, writer, char):
        shared = self.phase34
        can = self.gen.canonical(char)[0]
        p, gain = self.engine.transform(
            shared["profiles"][writer][shared["base"]],
            char,
            can,
            "mean",
            1.0,
            guard=0.75,
        )
        offset = shared["aspect_offsets"][writer]
        paths = calibrate(
            p, offset.get(family(char), offset["all"]), shared["strength"], can
        )
        return [x - 54.5 for x in paths], gain

    def predict(self, fit, char, mode, strength=1.0):
        key = (id(fit), char, mode, strength)
        if key not in self.predictions:
            self.predictions[key] = self._predict(fit, char, mode, strength)
        return self.predictions[key]

    def _predict(self, fit, char, mode, strength):
        if mode == "layout_guard":
            base = self.canonical(char)
            raw, _ = self.predict(fit, char, "unguarded")
            signature = quality_signature(base)
            for gain in (1.0, 0.7, 0.4):
                trial = (
                    raw
                    if gain == 1.0
                    else [
                        polyline(p, smooth=True)
                        for p in (1 - gain) * samples(base) + gain * samples(raw)
                    ]
                )
                issues = new_quality_issues(signature, quality_signature(trial))
                if (
                    not issues["lost_connections"]
                    and not issues["added_reversals"]
                    and issues["changed_crossings"] <= 1
                ):
                    return trial, gain
            return self.predict(fit, char, "style")
        if mode == "hybrid":
            base = samples(self.predict(fit, char, "unguarded")[0])
            extension = samples(self.predict(fit, char, "hierarchical")[0])
            return [
                polyline(p, smooth=True)
                for p in base * (1 - strength) + extension * strength
            ], strength
        if mode in {"style", "unguarded"}:
            p, gain = self.engine.transform(
                fit["style"],
                char,
                self.gen.canonical(char)[0],
                "mean",
                1.0,
                guard=0.75 if mode == "style" else 0,
            )
            return [x - 54.5 for x in p], gain
        return fit[mode].predict(
            self.gen.glyphs[char], self.canonical(char), strength
        ), strength


def row_metrics(exp, row, cohort, fit, selection=None, materialize=True):
    item = exp.item(row, materialize=materialize)
    glyph, canonical, teacher, ink = item[:4]
    modes = {"canonical": (canonical, 0), "teacher": (teacher, 0)}
    if materialize and item[4]:
        modes["native"] = (item[4], 0)
    for key in METHODS[3:-1]:
        modes[key] = exp.predict(fit, row["character"], key)
    if cohort in {"shared_component", "other_unseen"}:
        modes["phase34"] = exp.earlier(row["writer"], row["character"])
    if selection:
        modes["selected"] = exp.predict(fit, row["character"], *selection)
    result = []
    for name, (prediction, gain) in modes.items():
        # Native branches are unordered and cannot claim any stroke ID.
        reference = teacher if name != "native" else []
        result.append(
            {
                "cohort": cohort,
                "sample": row["sample"],
                "writer": row["writer"],
                "character": row["character"],
                "method": name,
                "effective_gain": gain,
                **evaluate(glyph, canonical, reference, prediction, ink),
            }
        )
    return result


def summaries(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    numbers = set().union(*(r.keys() for r in rows)) - {
        "sample",
        "writer",
        "character",
        "method",
        "cohort",
    }
    return [
        {
            **dict(zip(keys, k, strict=True)),
            "n": len(items),
            **{
                key: mean(v)
                if (v := [r[key] for r in items if r.get(key) is not None])
                else None
                for key in sorted(numbers)
            },
        }
        for k, items in sorted(groups.items())
    ]


def select(exp, rows, fits):
    trials = []
    names = [("style", 1.0), ("unguarded", 1.0), ("layout_guard", 1.0)] + [
        (m, s)
        for m in ("field", "components", "hierarchical", "hybrid")
        for s in (0.35, 0.65, 1.0)
    ]
    for mode, strength in names:
        scores = []
        for row in rows:
            glyph, canonical, teacher, ink = exp.item(row)
            curves, _ = exp.predict(
                fits[row["writer"]], row["character"], mode, strength
            )
            scores.append(evaluate(glyph, canonical, teacher, curves, ink))
        metrics = {
            k: mean(s[k] for s in scores)
            for k in (
                "ink_chamfer",
                "ink_aspect_error",
                "ink_axis_error_deg",
                "local_error",
            )
        }
        objective = (
            metrics["ink_chamfer"]
            + 2 * metrics["ink_aspect_error"]
            + 0.015 * metrics["ink_axis_error_deg"]
            + 0.2 * metrics["local_error"]
        )
        trials.append(
            {"mode": mode, "strength": strength, "objective": objective, **metrics}
        )
    best = min(trials, key=lambda r: r["objective"])
    return (best["mode"], best["strength"]), trials


def gallery(exp, rows, fits, repeat_fits, choice):
    names = [
        "Raw crop",
        "Observed ink",
        "Native vector",
        "Stored teacher",
        "StyleEngine",
        "Learned identity",
        "Selected transfer",
        "KanjiVG",
    ]
    tile = 154
    frame = Image.new("RGB", (tile * len(names), 34 + len(rows) * tile), "#f0f4f2")
    draw = ImageDraw.Draw(frame)
    font = ImageFont.load_default(size=13)
    for i, name in enumerate(names):
        draw.text((i * tile + 5, 9), name, font=font, fill="#174337")
    for j, (label, row) in enumerate(rows):
        y = 34 + j * tile
        _, canonical, teacher, ink, native = exp.item(row, True)
        fit = (
            repeat_fits.get((row["writer"], row["source_page"]), fits[row["writer"]])
            if label == "repeat"
            else fits[row["writer"]]
        )
        panels = [
            None,
            [ink],
            sample(native),
            sample(teacher),
            sample(exp.predict(fit, row["character"], "style")[0]),
            sample(exp.predict(fit, row["character"], "identity")[0]),
            sample(exp.predict(fit, row["character"], *choice)[0]),
            sample(canonical),
        ]
        page = exp.page(row["source_page"])
        source = page.working.crop(row["box"])
        scale = exp.space(row)[1] * 1.21
        thumb = source.resize(
            tuple(max(1, round(v * scale)) for v in source.size),
            Image.Resampling.LANCZOS,
        )
        for i, paths in enumerate(panels):
            x = tile * i
            draw.rectangle(
                (x + 2, y + 2, x + tile - 3, y + tile - 4),
                fill="white",
                outline="#ccd8d3",
            )
            ox, oy = x + tile // 2, y + tile // 2 - 7
            if paths is None:
                visible = thumb.crop(
                    (
                        max(0, (thumb.width - 146) // 2),
                        max(0, (thumb.height - 120) // 2),
                        min(thumb.width, (thumb.width + 146) // 2),
                        min(thumb.height, (thumb.height + 120) // 2),
                    )
                )
                frame.paste(
                    visible, (ox - visible.width // 2, oy - visible.height // 2)
                )
            else:
                for path in paths:
                    pts = np.asarray(path) * 1.21 + [ox, oy]
                    if i == 1:
                        for a, b in pts:
                            draw.ellipse(
                                (a - 0.7, b - 0.7, a + 0.7, b + 0.7), fill="#16332c"
                            )
                    elif len(pts) > 1:
                        draw.line(
                            [tuple(p) for p in pts],
                            fill="#16332c",
                            width=2,
                            joint="curve",
                        )
            if not i:
                draw.text(
                    (x + 6, y + tile - 21),
                    f"{label} {row['source_page']}/{row['index']}",
                    font=font,
                    fill="#174337",
                )
    from io import BytesIO

    image = BytesIO()
    frame.save(image, format="PNG")
    atomic_bytes(exp.out / "ladder.png", image.getvalue())


def run(root):
    exp = Experiment(root)
    by_writer = defaultdict(list)
    for r in exp.support:
        by_writer[r["writer"]].append(r)
    fits = {w: exp.fit(rows) for w, rows in by_writer.items()}
    seen_tags = {w: exp.templates(rows) for w, rows in by_writer.items()}
    choice, trials = select(exp, exp.query["validation"], fits)
    print("Validation chose", choice, flush=True)
    rows = []
    cases = []
    repeats = {}
    for row in exp.support:
        rows.extend(row_metrics(exp, row, "seen", fits[row["writer"]], choice))
        training = [
            r
            for r in by_writer[row["writer"]]
            if r["source_page"] != row["source_page"]
        ]
        if not any(r["character"] == row["character"] for r in training):
            continue
        key = (row["writer"], row["source_page"])
        if key not in repeats:
            repeats[key] = exp.fit(training)
        rows.extend(row_metrics(exp, row, "repeat", repeats[key], choice))
        cases.append(("repeat", row))
    print("Seen and separate-page repeats scored", flush=True)
    missing = set()
    for row in exp.query["test"]:
        if row["writer"] not in fits:
            missing.add(row["writer"])
            continue
        tags = exp.templates([row])
        cohort = (
            "shared_component" if tags & seen_tags[row["writer"]] else "other_unseen"
        )
        evidence = row_metrics(exp, row, cohort, fits[row["writer"]], choice)
        rows.extend(evidence)
        cases.append((cohort, row))
    export_csv(exp.out / "per-glyph.csv", rows)
    export_csv(exp.out / "summary.csv", summaries(rows, ("cohort", "method")))
    export_csv(exp.out / "writers.csv", summaries(rows, ("cohort", "writer", "method")))
    export_csv(exp.out / "validation.csv", trials)
    picked = [("seen", exp.support[0])]
    for name in ("repeat", "shared_component", "other_unseen"):
        group = [r for c, r in cases if name == c]
        score = defaultdict(dict)
        for row in rows:
            if row["cohort"] == name:
                score[row["sample"]][row["method"]] = row["ink_chamfer"]
        if group:
            rank = lambda r, values=score: (
                values[r["sample"]]["style"] - values[r["sample"]]["selected"]
            )
            picked.append((name, max(group, key=rank)))
            if name != "repeat":
                picked.append((name, min(group, key=rank)))
    gallery(exp, picked, fits, repeats, choice)
    write_json(
        exp.out / "provenance.json",
        {
            "selection": choice,
            "missing_writers": sorted(missing),
            "gallery": [[c, r["sample"], r["character"]] for c, r in picked],
            "support_ids": [r["sample"] for r in exp.support],
            "page_scales": exp.scale,
        },
    )
    documents(exp, fits, choice)
    structural(exp, fits, choice)


def documents(exp, fits, choice):
    from ..phase30.paragraph import runs
    from ..phase34.generate import svg

    groups = defaultdict(list)
    for r in exp.query["test"]:
        if r["writer"] in fits:
            groups[r["writer"], r["source_page"]].append(r)
    line_data = []
    for (writer, page), group in groups.items():
        for line in runs(group):
            text = "".join(r["character"] for r in line)
            for mode in ("style", "selected"):
                option = choice if mode == "selected" else ("style", 1.0)
                paths = [exp.predict(fits[writer], c, *option)[0] for c in text]
                paths = place(paths, text, line[0]["direction"], "constant_gap", 0.11)
                line_data.append(
                    {
                        "writer": writer,
                        "page": page,
                        "text": text,
                        "method": mode,
                        **line_errors(paths, line),
                    }
                )
    export_csv(exp.out / "lines.csv", line_data)
    previews = []
    for writer in sorted({w for w, _ in groups}):
        previews.append([])
        for label, option in [
            ("style", ("style", 1.0)),
            ("selected", choice),
            ("canonical", None),
        ]:
            paths = [
                exp.predict(fits[writer], c, *option)[0] if option else exp.canonical(c)
                for c in TEXT
            ]
            entries = place(paths, TEXT, "horizontal", "constant_gap", 0.11)
            previews[-1].append((None, [p for g in entries for p in sample(g)], writer))
            doc = {
                "text": TEXT,
                "writer": writer,
                "stroke_order": "template_inferred",
                "method": label,
                "glyphs": [
                    {
                        "character": c,
                        "strokes": [
                            {"id": s.id, "cubics": p.tolist()}
                            for s, p in zip(
                                exp.gen.glyphs[c].strokes, curves, strict=True
                            )
                        ],
                    }
                    for c, curves in zip(TEXT, entries, strict=True)
                ],
            }
            stem = exp.out / f"{writer}-{label}"
            write_json(stem.with_suffix(".json"), doc)
            atomic_bytes(stem.with_suffix(".svg"), svg(doc).encode())

    from ..phase34.visuals import sheet

    sheet(
        exp.out / "text.png",
        "Unseen text / common vector scale and line width",
        ["StyleEngine", "Validation-selected", "KanjiVG"],
        previews,
        (390, 110),
        shared=True,
    )


def structural(exp, fits, choice):
    rows = []
    seen = set()
    for row in exp.query["test"]:
        w, c = row["writer"], row["character"]
        if w not in fits or (w, c) in seen:
            continue
        seen.add((w, c))
        expected = quality_signature(exp.canonical(c))
        for label, option in (
            ("style", ("style", 1.0)),
            ("unguarded", ("unguarded", 1.0)),
            ("layout_guard", ("layout_guard", 1.0)),
            ("selected", choice),
        ):
            curves, gain = exp.predict(fits[w], c, *option)
            found = quality_signature(curves)
            rows.append(
                {
                    "writer": w,
                    "character": c,
                    "method": label,
                    "gain": gain,
                    **new_quality_issues(expected, found),
                }
            )
    export_csv(exp.out / "structure.csv", rows)


if __name__ == "__main__":
    run(Path.cwd())
