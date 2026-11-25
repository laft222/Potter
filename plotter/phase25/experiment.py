"""Run the same passages through the baseline, ablations, and writer blends."""

from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.distance import cdist

from ..data import read_json, write_json
from ..geometry import evaluate, glyph_transform
from ..phase12.curves import KNOTS
from ..phase23.gallery import comparison_sheet, export
from ..phase24.service import ImageStudio
from ..stroke_evaluate import export_csv
from .common import bounds, category, cloud, variant_of
from .layout import optical_distance
from .service import Composer
from .shape import SHAPE_GROUPS


def presets(writers):
    a, b, c = list(writers)[:3]
    shape = {
        "whole": {a: 1.0},
        "stroke": {a: 1.0},
        "component": {b: 1.0},
        "space": {b: 1.0},
        "marks": {c: 1.0},
    }
    layout = {g: {c: 1.0} for g in ("script", "layout", "rhythm")}
    options = {
        "classic": {},
        "layout": layout,
        "shape": shape,
        "combined": {**shape, **layout},
    }
    for name, fraction in (("blend-25", 0.25), ("blend-75", 0.75)):
        options[name] = {
            **options["combined"],
            "stroke": {a: fraction, b: 1 - fraction},
            "space": {a: 1 - fraction, b: fraction},
        }
    return options


def layers(doc):
    return [
        [np.asarray(s["curve_parameters"]["segments"]) for s in g["strokes"]]
        for g in doc["glyphs"]
    ]


def stats(doc, baseline, composer):
    by_script = {}
    raw, internal, mark_body, mark_pair, mixed, local = [], [], [], [], [], []
    previous = None
    base = layers(baseline)
    axis = int(doc.get("phase25", {}).get("direction") == "vertical")
    for g, paths, old in zip(doc["glyphs"], layers(doc), base, strict=True):
        points = cloud(paths, 32)
        extent = np.ptp(bounds(points), axis=0)
        kind = category(g["character"])
        by_script.setdefault(kind, []).append(extent[1])
        if previous and previous[0] == g["line"]:
            v, low, sections = optical_distance(previous[1], points, axis)
            raw.append((v, low, sections))
        previous = (g["line"], points)
        if len(paths) > 1:
            separated = []
            for a, b in combinations(paths, 2):
                # Contact is not an empty channel. Summarize gaps between distinct ink paths.
                dist = float(cdist(cloud([a]), cloud([b])).min())
                if dist >= 2.0:
                    separated.append(dist)
            if separated:
                internal.append(float(np.median(separated)))
        split = variant_of(g["character"], composer.glyphs)
        if split:
            body = cloud(paths[: split[2]])
            accents = paths[split[2] :]
            mark_body.append(float(cdist(body, cloud(accents)).min()))
            if len(accents) == 2:
                mark_pair.append(
                    float(cdist(cloud(accents[:1]), cloud(accents[1:])).min())
                )
        if len(paths) == len(old):
            old_points = cloud(old, 32)

            def norm(x):
                return (
                    (x - bounds(x).mean(0))
                    / max(np.ptp(bounds(x), axis=0).max(), 1.0)
                    * 80
                )

            distances = cdist(norm(points), norm(old_points))
            local.append(
                (distances.min(axis=0).mean() + distances.min(axis=1).mean()) / 2
            )
        mixed.append(g.get("phase25_shape_applied", 0.0))

    def median(seq):
        return float(np.median(seq)) if len(seq) else None

    return {
        "glyphs": len(doc["glyphs"]),
        "strokes": sum(len(g["strokes"]) for g in doc["glyphs"]),
        "ink_box_width": float(
            np.ptp(bounds(cloud([p for seq in layers(doc) for p in seq], 10)), axis=0)[
                0
            ]
        ),
        "optical_gap_median": median([r[0] for r in raw]),
        "optical_gap_min": min([r[0] for r in raw], default=None),
        "glyph_pair_close_under_3_2": sum(r[1] < 3.2 for r in raw),
        "internal_stroke_gap_median": median(internal),
        "kana_kanji_height_ratio": median(by_script["hiragana"])
        / median(by_script["kanji"])
        if "hiragana" in by_script and "kanji" in by_script
        else None,
        "minimum_mark_body_gap": min(mark_body, default=None),
        "minimum_dakuten_pair_gap": min(mark_pair, default=None),
        "mark_body_close_under_3_2": sum(g < 3.2 for g in mark_body),
        "dakuten_pair_close_under_2_7": sum(g < 2.7 for g in mark_pair),
        "mean_shape_delta_from_classic": float(np.mean(local)),
        "style_glyphs": sum(g > 0 for g in mixed),
        "style_glyphs_reduced": sum(0 < g < 0.999 for g in mixed),
    }


def feature_dependencies(composer, characters, writers):
    rows = []
    for writer in writers:
        found = {group: [] for group in SHAPE_GROUPS}
        p = composer.profile(writer)["learned"]
        for char in sorted(
            set(characters) & composer.gen.glyphs.keys() - set(composer.gen.punctuation)
        ):
            fields = composer.mixer.fields(p, char)
            for g, values in fields.items():
                if g == "whole":
                    glyph = composer.gen.glyphs[char]
                    markers = np.stack(
                        [evaluate(s.cubics, KNOTS) for s in glyph.strokes]
                    )
                    values = glyph_transform(markers, values) - markers
                found[g].extend(np.asarray(values).ravel().tolist())
        for a, b in combinations(found, 2):
            x, y = (np.array(found[k]) for k in (a, b))
            denom = np.linalg.norm(x) * np.linalg.norm(y)
            rows.append(
                {
                    "writer": writer,
                    "first": a,
                    "second": b,
                    "displacement_cosine": float(np.dot(x, y) / denom)
                    if denom
                    else None,
                }
            )
    return rows


def mark_audit_sheet(study):
    """Keep reviewed source pixels visibly separate from generated centerlines."""
    raw = read_json(study.output / "mark-observations.json")
    annotations = [
        r
        for r in raw
        if r.get("reviewed_annotation") and r["character"] in ("で", "ピ")
    ]
    canvas = Image.new("RGB", (770, 110 + 220 * ((len(annotations) + 3) // 4)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    draw.text(
        (20, 20),
        "Real handwriting   |   IngCrowd Japanese Office Memo   |   CC BY-NC 4.0",
        font=font,
        fill="#191919",
    )
    draw.text(
        (20, 46),
        "Red   Phase 2.4 character box      Blue   reviewed body      Green   reviewed mark",
        font=font,
        fill="#191919",
    )
    for n, r in enumerate(annotations):
        page = study.previous / "pages" / r["writer"] / "working.png"
        annotation = r["reviewed_annotation"]
        old = r["phase24_box"]
        boxes = [old, annotation["body"], *annotation["marks"]]
        x0, y0, x1, y1 = boxes_to_roi(boxes)
        with Image.open(page) as original:
            crop = original.convert("RGB").crop((x0, y0, x1, y1))
        scale = min(160 / crop.width, 165 / crop.height)
        crop = crop.resize(
            (round(crop.width * scale), round(crop.height * scale)),
            Image.Resampling.LANCZOS,
        )
        guide = ImageDraw.Draw(crop)
        for box, color in zip(
            boxes,
            ["#b85755", "#256283", *(["#208756"] * len(annotation["marks"]))],
            strict=True,
        ):
            a, b, c, d = box
            guide.rectangle(
                (
                    (a - x0) * scale,
                    (b - y0) * scale,
                    (c - x0) * scale,
                    (d - y0) * scale,
                ),
                outline=color,
                width=2,
            )
        x, y = 20 + 185 * (n % 4), 85 + 220 * (n // 4)
        canvas.paste(crop, (x, y))
        draw.text((x, y + 174), r["writer"], font=font, fill="#191919")
    canvas.save(study.output / "examples" / "mark-crop-audit.png")


def boxes_to_roi(boxes):
    return (
        min(b[0] for b in boxes) - 7,
        min(b[1] for b in boxes) - 7,
        max(b[2] for b in boxes) + 7,
        max(b[3] for b in boxes) + 7,
    )


def compare(study):
    output = study.output
    composer = Composer(study.studio(), output, study.previous)
    images = ImageStudio(composer.studio, study.previous / "dependencies")
    recipes = presets(composer.meta["writers"])
    first = next(iter(composer.meta["writers"]))
    write_json(output / "presets.json", recipes)
    names = {
        "classic": "Phase 2 基準",
        "phase24": "Phase 2.4 個人学習 006",
        "layout": "文章配置のみ",
        "shape": "筆跡合成のみ",
        "combined": "文章配置＋筆跡合成",
        "blend-25": "筆画の筆記者A比率 25%",
        "blend-75": "筆画の筆記者A比率 75%",
        "vertical": "縦書き 横書き資料から推定",
    }
    comparisons = []
    letters = []
    for passage in ("letter", "daily", "marks", "mixed"):
        text = study.setup[passage]
        payload = {
            "text": text,
            "seed": study.setup["seed"],
            "variation": 0.35,
            "columns": 24,
        }
        docs = {
            k: composer.render(
                {**payload, "recipe": r, "strength": 0 if k == "classic" else 1}
            )
            for k, r in recipes.items()
        }
        can_use_previous = all(c in composer.gen.glyphs or c in " \n　" for c in text)
        if can_use_previous:
            docs["phase24"] = images.render(
                {**payload, "profile": composer.profile(first)["learned"]}
            )["document"]
        docs["vertical"] = composer.render(
            {
                **payload,
                "direction": "vertical",
                "recipe": recipes["combined"],
                "columns": 12 if passage == "mixed" else 16,
            }
        )
        folder = output / "examples" / passage
        for name, doc in docs.items():
            export(folder, name, doc)
            comparisons.append(
                {
                    "passage": passage,
                    "mode": name,
                    **stats(doc, docs["classic"], composer),
                }
            )
        order = (
            "classic",
            "phase24",
            "layout",
            "shape",
            "combined",
            "blend-25",
            "blend-75",
        )
        comparison_sheet(
            folder, "comparison", [(names[k], docs[k]) for k in order if k in docs]
        )
        if passage == "letter":
            letters = [
                (names[k], docs[k]) for k in ("classic", "layout", "shape", "combined")
            ]
    isolated_text = "清様御議でだぱピ"
    feature_docs = []
    for group in recipes["combined"]:
        doc = composer.render(
            {
                "text": isolated_text,
                "variation": 0,
                "seed": study.setup["seed"],
                "recipe": {group: recipes["combined"][group]},
            }
        )
        feature_docs.append((group, doc))
    comparison_sheet(
        output / "examples",
        "features",
        [
            (
                "基準",
                composer.render({"text": isolated_text, "strength": 0, "variation": 0}),
            ),
            *feature_docs,
        ],
    )
    comparison_sheet(output / "examples", "letter-ablation", letters)
    mark_audit_sheet(study)
    held_chars = sorted(
        set(study.setup["letter"].replace("\n", "")) - set(composer.gen.punctuation)
    )
    membership = {
        w: {
            "known": sorted(
                set(composer.profile(w)["learned"]["trained_characters"])
                & set(held_chars)
            ),
            "unseen": sorted(
                set(held_chars)
                - set(composer.profile(w)["learned"]["trained_characters"])
            ),
        }
        for w in composer.meta["writers"]
    }
    deps = feature_dependencies(composer, held_chars, composer.meta["writers"])
    motion_doc = composer.render(
        {
            "text": "御礼でA4。",
            "recipe": recipes["combined"],
            "direction": "vertical",
            "columns": 8,
        }
    )
    motion = composer.studio.motion(motion_doc, composer.gen, ("gesture", "a1"))
    write_json(
        output / "motion-compatibility.json", {"document": motion_doc, "motion": motion}
    )
    export_csv(output / "comparison.csv", comparisons)
    export_csv(output / "feature-dependencies.csv", deps)
    write_json(
        output / "comparison.json",
        {
            "rows": comparisons,
            "letter_character_membership": membership,
            "feature_dependencies": deps,
            "mixed_baseline_availability": "Phase 2 geometry with stroke reference extensions. Phase 2.4 cannot produce this complete passage.",
        },
    )
