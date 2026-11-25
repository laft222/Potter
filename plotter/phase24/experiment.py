"""Reproducible image-based writer adaptation and held-out evaluation."""

import tomllib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..data import read_json, write_json
from ..phase22.service import Studio
from ..phase23.gallery import comparison_sheet, export
from ..phase23.geometry import score
from ..stroke_evaluate import export_csv
from ..stroke_metrics import mean_metrics
from .diagnostics import balance, secondary
from .estimate import derive
from .model import METHODS, ink_distance, lookup_prior, writer_prior
from .ocr import analyze, distance, normalize
from .service import ImageStudio

METHOD_LABELS = {
    "classic": "基準スタイル",
    "reference": "KanjiVG",
    "stroke_rbf": "筆画RBF",
    "hierarchical": "階層RBF",
    "gnn": "階層GNN",
    "geometry": "画像・形状特徴",
    "sdt_writer": "画像・SDT筆記者特徴",
}


class Study:
    def __init__(self, config="phase24.toml", output=None):
        config = Path(config).resolve()
        self.base = config.parent
        setup = tomllib.loads(config.read_text())
        self.setup = setup["study"]
        self.dataset = setup["dataset"]
        self.output = (
            Path(output).resolve() if output else self.base / self.setup["output"]
        )
        self.detector = self.base / self.setup["detector"]

    @property
    def studio(self):
        return Studio(self.base / self.setup["phase21"], self.output)


def identifier(number):
    return f"handwriting_{number:03d}"


def page_records(study, only=None):
    gen = study.studio.generator("klee")
    for source in sorted((study.output / "sources").glob("handwriting_*.jpg")):
        if only and source.stem != only:
            continue
        page = study.output / "pages" / source.stem
        page.mkdir(parents=True, exist_ok=True)
        meta_path = page / "ocr.json"
        working = page / "working.png"
        if meta_path.is_file() and working.is_file():
            img, meta = Image.open(working), read_json(meta_path)
        else:
            from ..data import digest

            img, meta = analyze(
                source,
                study.detector,
                transcript=study.setup["prompt"],
                corrected_path=working,
            )
            meta["source"] = {
                **study.dataset,
                "original": str(source),
                "image_sha256": digest(source),
                "writer_id": source.stem,
            }
            write_json(meta_path, meta)
        edits_file = page / "corrections.json"
        rows = derive(
            img,
            meta,
            gen,
            edits=read_json(edits_file) if edits_file.is_file() else None,
        )
        write_json(page / "strokes.json", rows)
        preview = img.convert("RGB")
        draw = ImageDraw.Draw(preview)
        for row in rows:
            draw.rectangle(
                row["box"],
                outline="#246b65" if row["state"] == "accepted" else "#b35b45",
                width=2,
            )
        preview.save(page / "boxes.png")
        print(source.stem, len(rows), Counter(r["state"] for r in rows), flush=True)


def load_pages(study):
    pages = {}
    for number in (*study.setup["calibration"], *study.setup["evaluation"]):
        p = study.output / "pages" / identifier(number)
        analysis = read_json(p / "ocr.json")
        page = read_json(p / "strokes.json")
        for r in page:
            r["page"] = 0
        pages[number] = (analysis, page, Image.open(p / "working.png").convert("L"))
    return pages


def select_support(rows, heldout, seed):
    # Rank by confidence, with coverage across scripts and no repeated query identity.
    groups = {}
    for row in rows:
        c = row["character"]
        if row["state"] == "accepted" and c not in heldout:
            groups.setdefault(c, []).append(row)
    from .model import family

    rng = np.random.default_rng(seed)
    queues = {kind: [] for kind in ("kanji", "hiragana", "katakana")}
    for c, items in groups.items():
        queues[family(c)].append((rng.random(), max(r["confidence"] for r in items), c))
    for q in queues.values():
        q.sort(key=lambda r: (-r[1], r[0]))
    order = []
    while any(queues.values()):
        for q in queues.values():
            if q:
                order.append(q.pop(0)[2])
    return groups, order


def summarize(rows):
    records = {}
    for row in rows:
        for writer in ("all", row["writer"]):
            key = (writer, row["budget"], row["case"], row["method"])
            records.setdefault(key, []).append(row)
    return [
        {
            "writer": w,
            "budget": b,
            "case": c,
            "method": m,
            "n": len(r),
            "used_support_mean": float(np.mean([x["support_count"] for x in r])),
            **mean_metrics(
                [
                    {
                        k: x.get(k)
                        for k in (
                            "glyph_chamfer",
                            "matched_frechet",
                            "ink_chamfer",
                            "applied_strength",
                            "component_center_distance",
                            "cell_occupancy_tv",
                        )
                    }
                    for x in r
                ]
            ),
        }
        for (w, b, c, m), r in records.items()
    ]


def fit_and_evaluate(study, with_sdt=False):
    pages = load_pages(study)
    setup = study.setup
    seed = setup["seed"]
    heldout = set(setup["heldout"])
    ui = ImageStudio(study.studio, study.detector)
    model = ui.model
    priors = {}
    feature = None
    if with_sdt:
        from ..phase23.sdt import COMMIT
        from .embedding import SDTWriter

        cache = study.base / "runs/phase2.3/inputs/sdt"
        feature = SDTWriter(cache / f"SDT-{COMMIT}", cache / "japanese.pth")
    selection = {}
    for number, (_, rows, _) in pages.items():
        selection[number] = select_support(rows, heldout, seed)
    if feature:
        for budget in setup["budgets"]:
            embeddings = []
            profiles = []
            for number in setup["calibration"]:
                meta, _, im = pages[number]
                groups, order = selection[number]
                samples = [r for c in order[:budget] for r in groups[c]]
                sig = feature.extract([im], samples)
                profile = model.train(
                    samples, [meta], meta["source"], seed, signature=sig
                )
                embeddings.append(sig)
                profiles.append(profile)
            priors[budget] = writer_prior(embeddings, profiles)
        write_json(
            study.output / "sdt-writer-priors.json",
            {
                "encoder_sha256": feature.checkpoint,
                "calibration_writers": [identifier(n) for n in setup["calibration"]],
                "heldout_characters": setup["heldout"],
                "priors": priors,
            },
        )
    rows = []
    methods = ("reference", "classic", *(METHODS if feature else METHODS[:-1]))
    for number in dict.fromkeys((*setup["evaluation"], *setup["presets"])):
        meta, regions, im = pages[number]
        k = identifier(number)
        groups, order = selection[number]
        cases = (
            setup["budgets"]
            if number in setup["evaluation"]
            else [max(setup["budgets"])]
        )
        for budget in cases:
            samples = [r for c in order[:budget] for r in groups[c]]
            sig = feature.extract([im], samples) if feature else None
            p = (
                lookup_prior(priors[budget], sig)
                if feature and number in setup["evaluation"]
                else None
            )
            profile = model.train(
                samples, [meta], meta["source"], seed, signature=sig, prior=p
            )
            profile["ocr_pages"] = [
                {
                    k: meta[k]
                    for k in (
                        "raw_text",
                        "text",
                        "orientation",
                        "source",
                        "engine_revision",
                    )
                }
            ]
            profile["ocr_profile_source"] = {
                "encoder_sha256": feature.checkpoint if feature else None,
                "preserves_original": True,
                "requested_budget": budget,
                "heldout_characters": setup["heldout"],
            }
            path = study.output / "profiles" / f"{k}-{budget}.json"
            write_json(path, profile)
            if number not in setup["evaluation"]:
                continue
            for row in regions:
                c = row["character"]
                if row["state"] != "accepted":
                    continue
                case = (
                    "unseen"
                    if c in heldout
                    else "seen"
                    if c in order[:budget]
                    else None
                )
                if not case:
                    continue
                baseline = ui.gen.canonical(c)[0]
                for method in methods:
                    amount = 0.0
                    if method == "reference":
                        approx = [np.asarray(v) for v in row["reference"]]
                    elif method == "classic":
                        approx = baseline
                    else:
                        approx, amount = model.transform(
                            profile, c, baseline, method, 1.0, 0.0
                        )
                    reference = [np.asarray(v) for v in row["curves"]]
                    metrics = {
                        **score(approx, reference),
                        **balance(approx, reference, ui.gen.features(c)["parts"]),
                    }
                    rows.append(
                        {
                            "writer": k,
                            "budget": budget,
                            "support_count": len(profile["trained_characters"]),
                            "character": c,
                            "case": case,
                            "method": method,
                            "confidence": row["confidence"],
                            "document_region": row["index"],
                            "ink_chamfer": ink_distance(approx, row),
                            "applied_strength": amount,
                            **metrics,
                        }
                    )
    export_csv(study.output / "characters.csv", rows)
    summary = summarize(rows)
    export_csv(study.output / "methods.csv", summary)
    prompted = normalize(setup["prompt"])
    annotation = []
    for number, (meta, regions, _) in pages.items():
        p = study.output / "pages" / identifier(number)
        observed = meta["raw_text"].replace("\n", "")
        ts_path = p / "tesseract.txt"
        annotation.append(
            {
                "writer": identifier(number),
                "ocr_edit_distance_to_prompt": distance(observed, prompted),
                "prompt_characters": len(prompted),
                "n_regions": len(regions),
                "tesseract_edit_distance": distance(
                    normalize(ts_path.read_text()), prompted
                )
                if ts_path.is_file()
                else None,
                "accepted": sum(r["state"] == "accepted" for r in regions),
                "accepted_mean_skeletal_chamfer": float(
                    np.mean(
                        [
                            r["skeletal_chamfer"]
                            for r in regions
                            if r["state"] == "accepted"
                        ]
                    )
                ),
            }
        )
    write_json(
        study.output / "report.json",
        {
            "source": study.dataset,
            "settings": setup,
            "writer_split": {
                "calibration": setup["calibration"],
                "evaluation": setup["evaluation"],
            },
            "evaluation_kind": "static image and inferred centerline",
            "ocr_and_segmentation": annotation,
            "results": summary,
            "sdt_used": bool(feature),
            "sdt_encoder_sha256": feature.checkpoint if feature else None,
        },
    )
    secondary(study, ui, pages)
    showcase(study, ui, pages)


def showcase(study, ui, pages):
    dest = study.output / "examples"
    dest.mkdir(exist_ok=True)
    setup = study.setup
    text = setup["demo_text"]
    seed = setup["seed"]
    budget = max(setup["budgets"])
    common = {"text": text, "seed": seed, "variation": 0.0, "neatness": 1.0}
    base = ui.render({**common, "style": 0.0})["document"]
    docs = [("基準スタイル", base)]
    export(dest / "letters", "classic", base)
    for number in setup["presets"]:
        name = identifier(number)
        profile = read_json(study.output / "profiles" / f"{name}-{budget}.json")
        for strength in (0.5, 1.0, 1.5):
            document = ui.render({**common, "profile": profile, "style": strength})[
                "document"
            ]
            export(dest / "letters", f"{name}-{strength}", document)
            if strength == 1.0:
                docs.append((f"{name} | 画像から学習", document))
                image = Image.open(study.output / "sources" / f"{name}.jpg").convert(
                    "RGB"
                )
                image.thumbnail((1180, 580))
                # Join the untouched source visually to the independently generated different text.
                canvas = Image.open(
                    dest / "letters" / f"{name}-{strength}.png"
                ).convert("RGB")
                canvas.thumbnail((1180, 700))
                joint = Image.new(
                    "RGB",
                    (
                        max(image.width, canvas.width) + 30,
                        image.height + canvas.height + 72,
                    ),
                    "white",
                )
                draw = ImageDraw.Draw(joint)
                draw.text(
                    (15, 8), f"IngCrowd Inc. / {name} / CC BY-NC 4.0", fill="black"
                )
                joint.paste(image, (15, 28))
                draw.text(
                    (15, image.height + 34),
                    "Plotter / generated different passage from learned style",
                    fill="black",
                )
                joint.paste(canvas, (15, image.height + 55))
                joint.save(dest / f"{name}-source-and-letter.png")
    comparison_sheet(dest, "writer-comparison", docs)
    name = identifier(setup["presets"][1])
    profile = read_json(study.output / "profiles" / f"{name}-{budget}.json")
    options = [
        (
            str(level),
            ui.render({**common, "profile": profile, "style": level})["document"],
        )
        for level in (0, 0.5, 1, 1.5)
    ]
    comparison_sheet(dest, "style-strength", options)
    meta, rows, _ = pages[setup["presets"][1]]
    nine = [
        r
        for r in rows
        if r["state"] == "accepted" and r["character"] in setup["heldout"]
    ][:7]
    sample = "".join(r["character"] for r in nine)
    normal = ui.render({**common, "text": sample, "style": 0.0})["document"]
    predicted = ui.render(
        {**common, "text": sample, "profile": profile, "placement": 0.0}
    )["document"]
    source = ui.render({**common, "text": sample, "style": 0.0})["document"]
    reference = ui.render({**common, "text": sample, "style": 0.0})["document"]
    for doc, key in ((source, "curves"), (reference, "reference")):
        for g, r in zip(doc["glyphs"], nine, strict=True):
            for s, v in zip(g["strokes"], r[key], strict=True):
                s["curve_parameters"]["segments"] = (
                    np.asarray(v) + g["origin"]
                ).tolist()
    comparison_sheet(
        dest,
        "unseen-glyphs",
        [
            ("推定した手書き筆画", source),
            ("KanjiVG", reference),
            ("既存の基準スタイル", normal),
            ("画像学習プロファイル", predicted),
        ],
    )
    motion = ui.render(
        {**common, "text": "お礼", "profile": profile}, motion=("gesture",)
    )
    write_json(dest / "motion.json", motion)
