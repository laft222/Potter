"""Generate unseen kanji from checkpoints and pass mixed lettering to Phase 1.4."""

import unicodedata
from functools import cached_property, lru_cache

import numpy as np
from PIL import Image, ImageDraw

from ..data import Reference, digest, read_json, write_json
from ..export import write_png
from ..model import low_rank_modes
from ..phase12.curves import new_quality_issues, quality_signature, warp_glyph
from ..phase12.data import kana_glyphs, observed_samples
from ..phase13.letter import compose, glyph_curves, read_model, varied_curves
from ..phase13.render import export_document, paint
from ..phase14.experiment import simulate_set
from ..phase14.pipeline import scene_from_document
from ..stroke_evaluate import export_csv
from ..stroke_visuals import stroke_tile, typography
from .benchmark import cohort
from .data import EXAMPLES, LETTER, read_pack, write_pack
from .model import (
    METHODS,
    adapt,
    build_curves,
    component_apply,
    component_targets,
    predict,
    variants,
)
from .structure import FeatureStore, check_change, form_metrics

PUNCTUATION = "、。！？々"
STYLES = ("faithful", "letter")
INK = "#233947"
SUB = "#526875"
PAPER = "#edf1f3"


class Generator:
    def __init__(
        self,
        plan,
        model_path=None,
        method=None,
        style="letter",
        profile=None,
        use_fitted=False,
    ):
        self.plan = plan
        self.path = model_path or plan.output / "models" / f"{plan.primary}.json.gz"
        self.model = read_pack(self.path)
        if (
            self.model.get("kind") != "kanji-stroke-model"
            or self.model.get("schema") != 1
        ):
            raise ValueError("Invalid kanji checkpoint")
        self.model_hash = digest(self.path)
        phase13 = plan.phase14.source
        kana_path = phase13.output / "models" / f"{phase13.default}.json"
        self.kana = read_model(kana_path)
        self.kana_hash = digest(kana_path)
        with Reference(phase13.previous.base.reference) as table:
            if (
                table.source != self.model["source"]
                or table.source != self.kana["source"]
            ):
                raise ValueError("KanjiVG source does not match one of the checkpoints")
            self.glyphs = {c: table.read(c) for c in plan.repertoire if table.has(c)}
            self.kana_chars = kana_glyphs(table)
            self.glyphs.update(self.kana_chars)
            self.punctuation = {c: table.read(c) for c in PUNCTUATION if table.has(c)}
            self.glyphs.update(self.punctuation)
        self.features = FeatureStore(self.glyphs)
        self.method = method or self.model["default"]
        self.style = style
        if self.method not in METHODS or self.style not in STYLES:
            raise ValueError("Unknown method or generation style")
        needs_fitted = self.method not in {"glyph", "component"}
        if (
            needs_fitted
            and self.method not in self.model["models"]
            or self.method == "component"
            and "component" not in self.model
        ):
            raise ValueError("Method is unavailable in this checkpoint")
        self.coverage = set(self.model["coverage"])
        self.trained = set(self.model["train_characters"])
        self.adapter = None
        self.variation = self.model["variation"]
        self.writer = self.model["writer"]
        if profile is not None:
            raw = read_json(profile)
            if raw["method"] != self.method or (
                raw.get("model_sha256") and raw["model_sha256"] != self.model_hash
            ):
                raise ValueError(
                    "Writer profile belongs to a different method or checkpoint"
                )
            self.adapter = raw["adapter"]
            self.trained.update(self.adapter["train_characters"])
            self.variation = raw.get("variation", self.variation)
            self.writer = raw["writer"]
        self.use_fitted = use_fitted

    @cached_property
    def fitted(self):
        rows = read_pack(self.plan.output / "models" / "training-fit.json.gz")
        if (
            rows["split"] != "train"
            or rows["writer"] != self.model["writer"]
            or rows["source"] != self.model["source"]
        ):
            raise ValueError("Direct mode requires the matching training-only targets")
        return rows["rows"]

    def status(self, char):
        if char in self.punctuation:
            return "reference_punctuation"
        if char in self.kana_chars:
            return "phase13_kana"
        return (
            "seen"
            if char in self.trained
            else cohort(self.features(char), self.coverage)
        )

    @lru_cache(maxsize=4096)
    def canonical(self, char):
        glyph = self.glyphs[char]
        if char in self.kana_chars:
            curves, method = glyph_curves(self.kana, char)
            return curves, 1.0, f"phase13_{method}"
        if char in self.punctuation:
            return [s.cubics for s in glyph.strokes], 1.0, "reference_punctuation"
        kind = self.method
        if self.use_fitted and char in self.trained and char in self.fitted:
            row = self.fitted[char]
            g, local = np.asarray(row["global"]), np.asarray(row["local"])
            kind = "training_font_fit"
        else:
            g, local = predict(
                self.model, self.features(char), self.method, self.adapter
            )
        curves, scale = build_curves(glyph, g, local, self.style)
        return curves, scale, kind

    @lru_cache(maxsize=4096)
    def variant_signature(self, char):
        base, _, _ = self.canonical(char)
        return form_metrics(base), quality_signature(base)

    def curve_for(self, glyph, index, seed, number, strength):
        char = glyph.character
        base, _, kind = self.canonical(char)
        if not number or not strength or char in self.punctuation:
            return base, base, 0.0, kind
        if char in self.kana_chars:
            candidate, amount = varied_curves(
                glyph, base, self.kana["variation"], seed, number, strength, index
            )
        else:
            signature, legacy = self.variant_signature(char)
            candidate, amount = variants(
                glyph,
                self.features(char),
                base,
                self.variation,
                seed,
                number,
                strength,
                index,
                baseline=signature,
            )
            if amount and any(
                new_quality_issues(legacy, quality_signature(candidate)).values()
            ):
                return base, base, 0.0, kind
        return base, candidate, amount, kind

    def normalize(self, text):
        clean = unicodedata.normalize("NFC", text).replace("\r\n", "\n")
        invalid = set(clean) - self.glyphs.keys() - {" ", "　", "\n"}
        if invalid or not (set(clean) & self.glyphs.keys()):
            raise ValueError(
                "Unsupported or empty letter text: " + "".join(sorted(invalid))
            )
        return clean

    def document(self, text, seed, number, strength, columns):
        writer = self.writer
        model = {
            **self.kana,
            "source": self.model["source"],
            "writer": writer.get("writer_id", writer["name"]),
            "writer_provenance": {
                "kanji": writer,
                "kana": self.kana["writer_provenance"],
            },
            "variation": self.variation,
        }
        source, curves = compose(
            text,
            self.glyphs,
            model,
            self.model_hash,
            seed,
            number,
            strength,
            columns,
            self.method,
            text_validator=self.normalize,
            curve_provider=lambda g, i: self.curve_for(g, i, seed, number, strength),
        )
        source["kind"] = "mixed-script-stroke-document"
        source["style"] = self.style
        source["kana_model_sha256"] = self.kana_hash
        for row in source["glyphs"]:
            char = row["character"]
            row["training_status"] = self.status(char)
            row["geometry_applied"] = self.canonical(char)[1]
        return source, curves


def export_text(
    generator, text, output, seed, number, strength, columns, motion=False, em=8.0
):
    if not (
        0 <= seed
        and 1 <= number <= 16
        and 0 <= strength <= 2
        and 1 <= columns <= 60
        and len(text) <= 220
    ):
        raise ValueError(
            "Invalid seed, variant count, strength, letter width or length"
        )
    rows = []
    for variant in range(number):
        doc, curve = generator.document(text, seed, variant, strength, columns)
        name = f"variant-{variant:02d}"
        files = export_document(output, name, doc, curve, "uniform")
        row = {
            "variant": variant,
            "files": files,
            "glyphs": len(doc["glyphs"]),
            "strokes": len(curve),
            "active": sum(g["variant_scale"] > 0 for g in doc["glyphs"]),
            "new_issues": sum(sum(g["new_issues"].values()) for g in doc["glyphs"]),
        }
        rows.append(row)
        if motion and variant == (1 if number > 1 else 0):
            scene = scene_from_document(doc, em, generator.kana_hash)
            simulate_set(output / "motion", generator.plan.phase14, scene)
    write_json(
        output / "index.json",
        {
            "seed": seed,
            "strength": strength,
            "method": generator.method,
            "style": generator.style,
            "model_sha256": generator.model_hash,
            "variants": rows,
        },
    )
    return rows


def rendering(curves, edge):
    return paint(curves, (109, 109), output_scale=edge / 109)


def title(draw, name, detail):
    draw.text((20, 10), name, font=typography(24, True), fill=INK)
    draw.text((21, 46), detail, font=typography(13), fill=SUB)


def grid(generator, output):
    whole = generator.plan.repertoire
    pages = []
    missing = []
    rows = []
    atlas_strokes = {}
    for page, start in enumerate(range(0, len(whole), 240), 1):
        block = whole[start : start + 240]
        cols, step, height = 15, 75, 86
        canvas = Image.new(
            "RGB",
            (38 + cols * step, 83 + height * ((len(block) + cols - 1) // cols)),
            PAPER,
        )
        draw = ImageDraw.Draw(canvas)
        title(
            draw,
            f"常用漢字ストローク {page:02d}",
            f"{start + 1}〜{start + len(block)} / {len(whole)}　文化庁の表順",
        )
        for i, char in enumerate(block):
            x = 20 + step * (i % cols)
            y = 78 + height * (i // cols)
            if char not in generator.glyphs:
                missing.append(char)
                continue
            curves, amount, method = generator.canonical(char)
            atlas_strokes[char] = [
                {
                    "id": stroke.id,
                    "order": i,
                    "components": stroke.component_path,
                    "segments": curve.round(6).tolist(),
                }
                for i, (stroke, curve) in enumerate(
                    zip(generator.glyphs[char].strokes, curves, strict=True), 1
                )
            ]
            canvas.paste(rendering(curves, 63), (x, y))
            draw.text((x + 2, y + 63), char, font=typography(14, True), fill=INK)
            draw.text(
                (x + 22, y + 67), f"{ord(char):04X}", font=typography(9), fill=SUB
            )
            rows.append(
                {
                    "character": char,
                    "page": page,
                    "unicode": f"U+{ord(char):04X}",
                    "source": method,
                    "training_status": generator.status(char),
                    "letter_scale": amount,
                    "strokes": len(curves),
                }
            )
        name = f"joyo-{page:02d}.png"
        write_png(
            output / name,
            canvas,
            {"coverage_start": start, "source": generator.model["source"]},
        )
        pages.append({"file": name, "start": start + 1, "end": start + len(block)})
    write_json(
        output / "index.json",
        {
            "covered": len(rows),
            "missing": missing,
            "pages": pages,
            "stroke_archive": "strokes.json.gz",
            "method": generator.method,
            "source": generator.model["source"],
        },
    )
    export_csv(output / "coverage.csv", rows)
    write_pack(
        output / "strokes.json.gz",
        {
            "source": generator.model["source"],
            "model_sha256": generator.model_hash,
            "method": generator.method,
            "coordinates": "kanjivg_109_top_left",
            "glyphs": atlas_strokes,
        },
    )


def comparison(generator, path):
    plan = generator.plan
    test = read_pack(plan.output / "teachers" / plan.primary / "test.json.gz")["rows"]
    train = read_pack(plan.output / "models" / "training-fit.json.gz")["rows"]
    characters = [
        c
        for c in "人月手明言木林森清河海感謝礼"
        if c in generator.glyphs and (c in test or c in train)
    ]
    methods = [("glyph", "文字単位")]
    if "component" in generator.model:
        methods.append(("component", "構成要素"))
    for method, label in (
        ("stroke_rbf", "筆画RBF"),
        ("gnn", "階層GNN"),
        ("hierarchical", "階層RBF"),
    ):
        if method in generator.model["models"]:
            methods.append((method, label))
    labels = ("基準", "Klee推定参考", *(label for _, label in methods), "手紙向け")
    edge, step = 91, 108
    canvas = Image.new(
        "RGB", (115 + step * len(labels), 87 + (edge + 16) * len(characters)), PAPER
    )
    draw = ImageDraw.Draw(canvas)
    title(
        draw,
        "学習済みと未知の漢字",
        "各色は筆画順。推定参考は評価用。未知字の生成には含めない。",
    )
    for i, label in enumerate(labels):
        draw.text((101 + i * step, 66), label, font=typography(13, True), fill=INK)
    for row, char in enumerate(characters):
        y = 90 + (edge + 16) * row
        glyph = generator.glyphs[char]
        teacher = train.get(char) or test[char]
        draw.text((20, y + 12), char, font=typography(22, True), fill=INK)
        draw.text(
            (20, y + 50),
            "学習済み" if generator.status(char) == "seen" else "未知",
            font=typography(12),
            fill=SUB,
        )
        cells = [
            [s.cubics for s in glyph.strokes],
            warp_glyph(glyph, teacher["global"], teacher["local"]),
        ]
        for method, _ in methods:
            g, local = predict(generator.model, generator.features(char), method)
            cells.append(build_curves(glyph, g, local, "faithful")[0])
        cells.append(generator.canonical(char)[0])
        for i, curves in enumerate(cells):
            canvas.paste(stroke_tile(curves, edge), (101 + i * step, y))
    write_png(path, canvas, {"source": generator.model["source"]})


def variation_sheet(generator, path):
    chars = "木林森清河海感謝心"
    edge, step = 91, 105
    canvas = Image.new("RGB", (93 + step * len(chars), 78 + step * 5), PAPER)
    draw = ImageDraw.Draw(canvas)
    title(draw, "同じ漢字の書き分け", "標準形と同じシードで再現できる4変種。強度0.46。")
    for row in range(5):
        y = 78 + step * row
        draw.text(
            (23, y + 35),
            "標準" if row == 0 else f"変種 {row}",
            font=typography(14, True),
            fill=INK,
        )
        for i, c in enumerate(chars):
            _, value, _, _ = generator.curve_for(
                generator.glyphs[c], i, generator.plan.seed, row, 0.46
            )
            canvas.paste(rendering(value, edge), (89 + step * i, y))
    write_png(path, canvas, {"source": generator.model["source"]})


def audit_variation(generator):
    sample = read_json(generator.plan.output / "split.json")["test"][:48]
    results = []
    for strength in (0.46, 0.92):
        for i, c in enumerate(sample):
            glyph = generator.glyphs[c]
            for variant in (1, 2, 3):
                base, after, amount, _ = generator.curve_for(
                    glyph, i, generator.plan.seed, variant, strength
                )
                issue = check_change(
                    generator.variant_signature(c)[0], form_metrics(after)
                )
                distance = np.mean(
                    [
                        np.linalg.norm(a - b, axis=-1).mean()
                        for a, b in zip(base, after, strict=True)
                    ]
                )
                results.append(
                    {
                        "character": c,
                        "variant": variant,
                        "strength": strength,
                        "factor": amount,
                        "control_displacement": float(distance),
                        **issue,
                    }
                )
    return results


def audit_letter_style(generator):
    sample = read_json(generator.plan.output / "split.json")["test"]
    placements = {
        part[:2]
        for char in generator.trained
        for part in generator.features(char)["parts"]
    }
    for char in sample:
        glyph = generator.glyphs[char]
        desc = generator.features(char)
        baseline = form_metrics([stroke.cubics for stroke in glyph.strokes])
        global_params, local = predict(
            generator.model, desc, generator.method, generator.adapter
        )
        for style in ("faithful", "letter"):
            curves, amount = build_curves(glyph, global_params, local, style)
            yield {
                "character": char,
                "style": style,
                "factor": amount,
                "parts_all_known_in_same_slot": all(
                    p[:2] in placements for p in desc["parts"]
                ),
                **check_change(baseline, form_metrics(curves), strict=False),
            }


def showcase(generator, output):
    export_text(
        generator,
        LETTER,
        output / "letter",
        generator.plan.seed,
        4,
        0.46,
        24,
        motion=True,
    )
    export_text(
        generator, EXAMPLES[:18], output / "variants", generator.plan.seed, 5, 0.46, 18
    )
    comparison(generator, output / "comparison.png")
    variation_sheet(generator, output / "variants.png")
    grid(generator, output / "joyo")
    export_csv(output / "variation-audit.csv", audit_variation(generator))
    export_csv(
        output / "letter-structure-audit.csv", list(audit_letter_style(generator))
    )


def observed_profile(generator, path, output):
    from collections import defaultdict

    provenance, rows = observed_samples(path, generator.glyphs)
    groups = defaultdict(list)
    for r in rows:
        if (
            r["character"] in generator.punctuation
            or r["character"] in generator.kana_chars
        ):
            raise ValueError("Include kanji in the Phase 2 writer profile")
        groups[r["character"]].append(r)
    support = []
    repeated = []
    for char, group in groups.items():
        global_center = np.mean([r["global"] for r in group], axis=0)
        local_center = np.mean([r["local"] for r in group], axis=0)
        support.append(
            (char, {"confidence": 1.0, "global": global_center, "local": local_center})
        )
        if len(group) > 1:
            repeated.extend(
                (
                    char,
                    np.asarray(r["global"]) - global_center,
                    np.asarray(r["local"]) - local_center,
                )
                for r in group
            )
    result = {
        "method": generator.method,
        "writer": {**provenance, "name": provenance["writer_id"]},
        "adapter": adapt(
            generator.model, support, generator.features, generator.method
        ),
        "model_sha256": generator.model_hash,
    }
    if len(repeated) >= 4 and len({c for c, _, _ in repeated}) >= 2:
        components, strokes = [], []
        for char, _, local in repeated:
            desc = generator.features(char)
            estimate = component_targets(desc, local)
            components.extend(estimate)
            strokes.extend(local - component_apply(desc, estimate))

        def modes(values):
            matrix = np.asarray(values)
            return low_rank_modes(matrix, np.ones(len(matrix)), 4)

        result["variation"] = {
            "source": "observed_within_writer_and_character",
            "global": modes([g for _, g, _ in repeated]),
            "component": modes(components),
            "stroke": modes(strokes),
        }
    write_json(output, result)
