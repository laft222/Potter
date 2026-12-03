"""Compare personalization on held-out manuscript pages and common Studio text."""

import base64
from collections import defaultdict
from io import BytesIO
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..geometry import CELL, arc_samples
from ..phase12.curves import new_quality_issues, quality_signature
from ..phase24.estimate import derive
from ..phase24.model import ink_distance
from ..phase25.common import variant_of
from ..phase28.quality import acceptable
from ..phase102.engine import marks_clear
from ..phase102.evaluate import geometry, grid, noop
from ..phase102.profiles import merge_profiles
from ..studio.service import Service
from .corpus import OUTPUT, SPLIT, load_pages

METHODS = {"legacy-single": "legacy", "legacy-multi": "legacy", "personal": "personal", "polished": "polished"}
BASE = {
    "glyph_engine": "phase102", "paper": "A5", "layout_mode": "fixed",
    "size": 7.5, "letter_gap": 0.65, "phrase_gap": 0, "ruling": "none", "parser": "off",
    "variation": 0, "legacy_method": "transfer",
}


def project(service, text, profile, objective, **cfg):
    return service.normalize({"text": text, "writer_profiles": [profile],
                              "settings": BASE | {"legacy_objective": objective} | cfg})


def page(service, item):
    return [g for sheet in service.pages(item, noop)[1][0] for g in sheet["glyphs"]]


def observations(engine, audit):
    with Image.open(BytesIO(base64.b64decode(audit["working_png"]))) as image:
        rows = derive(image, audit["analysis"], engine)
    return {r["index"]: r for r in rows if r["state"] == "accepted" and acceptable(r)}


def visual(service, profile):
    plain = (
        "いつもお世話になっております。\n"
        "窓辺でぱっと花が咲き、庭が明るくなりました。\n"
        "あたたかいお便りをいただき、ありがとうございました。\n"
        "がぎぐげご、ばびぶべぼ、ぱぴぷぺぽ。"
    )
    rows, output = [], {}
    old_glyphs = None
    for title, objective, layout in (("10.2", "legacy", "fixed"), ("Personal", "personal", "fixed"),
                                     ("Polished", "polished", "fixed"), ("Polished + optical layout", "polished", "auto")):
        item = project(service, plain, profile, objective, layout_mode=layout, variation=0.08)
        result = service.run(item, 0, "preview", noop, noop)
        glyphs = result["document"]["glyphs"]
        if old_glyphs is None:
            old_glyphs = glyphs
        structural = marks = total_marks = 0
        origins, baselines, line_sizes = [], {}, defaultdict(int)
        for old, new in zip(old_glyphs, glyphs, strict=True):
            a, b = geometry(old), geometry(new)
            x, y = new["placement"]["origin_mm"]
            baselines.setdefault(new["line"], y)
            line_sizes[new["line"]] += 1
            origins.append(np.linalg.norm(np.asarray(old["placement"]["origin_mm"]) - (x, y)))
            if a and len(a) == len(b):
                difference = new_quality_issues(quality_signature(a), quality_signature(b))
                structural += bool(difference["changed_crossings"] or difference["lost_connections"])
            engine = service.shapers["phase102"]
            c = new["character"]
            split = variant_of(c, engine.glyphs) if c in engine.glyphs else None
            if split and len(b) == len(engine.glyphs[c].strokes):
                total_marks += 1
                marks += int(marks_clear(b, split[2]))
        gap = [b["box_mm"][0] - a["box_mm"][2] for a, b in zip(glyphs, glyphs[1:]) if a["line"] == b["line"]]
        output[title] = {
            "structure_changed": structural, "marks_clear": marks, "marks_count": total_marks,
            "collisions": sum(w["code"] == "collision" for w in result["warnings"]),
            "max_origin_difference_mm": round(float(max(origins)), 4),
            "median_ink_gap_mm": round(float(np.median(gap)), 4),
            "line_pitch_mm": round(float(np.median(np.diff(list(baselines.values())))), 4),
            "lines_with_at_most_two_glyphs": sum(n <= 2 for n in line_sizes.values()),
        }
        if service.metadata()["ocr"]:
            auxiliary = service.run(item, 0, "ocr", noop, noop)
            output[title]["ocr_cer"] = auxiliary["cer"]
        image = Image.open(BytesIO(base64.b64decode(result["image"].split(",", 1)[1]))).convert("RGB")
        rows.append((title, image.crop((36, 72, image.width - 28, 497))))
    grid(rows, OUTPUT / "comparison.png")
    return output


def cases(service, corpus, training, rows):
    baseline = {(r["page"], r["line"], r["index"]): r for r in rows if r["method"] == "legacy-multi"}
    comparable = [r for r in rows if r["method"] == "personal" and r["unseen_all"]]

    def difference(row):
        key = (row["page"], row["line"], row["index"])
        return row["own"] - baseline[key]["own"]

    result = []
    for label, row in (("Largest gain", min(comparable, key=difference)), ("Largest loss", max(comparable, key=difference))):
        entry = next(e for e in corpus[row["page"]] if e["line"] == row["line"])
        audit = entry["audit"]
        query = audit["analysis"]
        region = query["regions"][row["index"]]
        with Image.open(BytesIO(base64.b64decode(audit["working_png"]))) as original:
            crop = original.crop(tuple(region["box"])).convert("RGB")
        crop.thumbnail((105, 105), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (480, 151), "white")
        draw = ImageDraw.Draw(card)
        font = ImageFont.load_default(size=13)
        draw.text((12, 8), "Manuscript crop", fill="#23332f", font=font)
        card.paste(crop, (12 + (115 - crop.width) // 2, 29 + (115 - crop.height) // 2))
        for i, (mode, title) in enumerate((("legacy", "Phase 10.2"), ("personal", "Personal"))):
            glyph = page(service, project(service, query["text"], training[row["writer"]], mode))[row["index"]]
            left = 165 + i * 155
            draw.text((left, 8), title, fill="#23332f", font=font)
            draw.rectangle((left, 29, left + 115, 144), outline="#e5e5e0")
            for path in geometry(glyph):
                points = arc_samples(path, 65) * 1.15 + [left, 29]
                draw.line([tuple(p) for p in points], fill="#262e2b", width=2)
        result.append((f"{label} / page {row['page']} / line {row['line'] + 1}", card))
    grid(result, OUTPUT / "heldout-cases.png")


def main():
    corpus = load_pages()
    service = Service("phase50.toml")
    try:
        engine = service.shapers["phase102"]
        training, single = {}, {}
        for writer, (train_pages, _) in SPLIT.items():
            docs = [row["profile"] for p in train_pages for row in corpus[p]]
            training[writer] = merge_profiles(docs, engine) if len(docs) > 1 else docs[0]
            single[writer] = docs[0]
        summary = []
        seen = {w: {r["character"] for r in profile["samples"]} for w, profile in training.items()}
        for writer, (_, held) in SPLIT.items():
            for p in held:
                for row in corpus[p]:
                    audit = row["audit"]
                    targets = observations(engine, audit)
                    text = audit["analysis"]["text"]
                    for name, objective in METHODS.items():
                        sources = single if name == "legacy-single" else training
                        render = {w: page(service, project(service, text, profile, objective))
                                  for w, profile in sources.items()}
                        for i, (first, *_) in enumerate(zip(*render.values(), strict=True)):
                            target = targets.get(i)
                            if not target or first["character"] != target["character"]:
                                continue
                            c = first["character"]
                            vectors = {w: geometry(glyphs[i]) for w, glyphs in render.items()}
                            if not all(vectors.values()):
                                continue
                            distances = {w: ink_distance([cubic * CELL / 100 for cubic in curves], target)
                                         for w, curves in vectors.items()}
                            summary.append({
                                "writer": writer, "page": p, "line": row["line"], "index": i, "character": c, "method": name,
                                "seen_own": c in seen[writer], "unseen_all": all(c not in chars for chars in seen.values()),
                                "own": distances[writer],
                                "other": [v for w, v in distances.items() if w != writer],
                                "fallback": render[writer][i].get("source_study", {}).get("fallback"),
                            })
                    print(f"{p}/{row['line']} {len(targets)}", flush=True)
        def aggregate(rows):
            return {
                "count": len(rows),
                "own_mean": round(float(np.mean([r["own"] for r in rows])), 4),
                "wins_with_half_credit_for_ties": round(float(np.mean([
                    0.5 if abs(r["own"] - y) < 1e-6 else float(r["own"] < y)
                    for r in rows for y in r["other"]
                ])), 4),
                "fallbacks": sum(bool(r["fallback"]) for r in rows),
            } if rows else {"count": 0}

        groups = defaultdict(list)
        for r in summary:
            groups[(r["method"], r["writer"])].append(r)
            groups[(r["method"], "all")].append(r)
        report = {method: {writer: {
            "all": aggregate(rows),
            "unseen_own": aggregate([r for r in rows if not r["seen_own"]]),
            "unseen_all": aggregate([r for r in rows if r["unseen_all"]]),
        } for writer in ["all", *SPLIT] if (rows := groups[(method, writer)])} for method in METHODS}
        (OUTPUT / "per-glyph.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        cases(service, corpus, training, summary)
        result = {
            "split": SPLIT,
            "train_regions": {w: len(p["samples"]) for w, p in training.items()},
            "train_distinct": {w: len({r["character"] for r in p["samples"]}) for w, p in training.items()},
            "metrics": report,
            "appearance": visual(service, training["jawild_8"]),
        }
        (OUTPUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    finally:
        service.close()


if __name__ == "__main__":
    main()
