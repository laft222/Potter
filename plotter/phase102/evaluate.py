"""Compare rendered Studio methods on a same-writer page held out from adaptation."""

import argparse
import base64
import json
from io import BytesIO
from math import ceil, floor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..geometry import CELL
from ..phase12.curves import new_quality_issues, quality_signature
from ..phase24.estimate import derive
from ..phase24.model import ink_distance
from ..phase28.quality import acceptable
from ..studio.service import Service
from .engine import marks_clear
from ..phase25.common import variant_of


def noop(*_):
    pass


def build_sample(service, root, manifest, output, page, line_index):
    meta = manifest["pages"][page]
    line = meta["polygons"][line_index]
    x, y = zip(*line["polygon"], strict=True)
    with Image.open(root / f"{page}.jpg") as image:
        crop = image.crop((max(0, floor(min(x)) - 14), max(0, floor(min(y)) - 12),
                          min(image.width, ceil(max(x)) + 14), min(image.height, ceil(max(y)) + 12)))
    filename = output / f"input-{page}.png"
    crop.save(filename)
    audit = service.run({
        "image": base64.b64encode(filename.read_bytes()).decode(),
        "name": f"JaWildText {page}", "license": manifest["license"], "transcript": line["text"],
    }, 0, "writer-ocr", noop, noop)
    profile = service.run(audit, 0, "writer-learn", noop, noop)["profile"]
    return audit, profile


def geometry(glyph):
    return [np.asarray(stroke["cubics"]) for stroke in glyph["local"]]


def grid(rows, path):
    width = max(image.width for _, image in rows)
    height = sum(image.height + 30 for _, image in rows)
    board = Image.new("RGB", (width, height), "#eeeee8")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=16)
    y = 0
    for name, image in rows:
        draw.text((18, y + 7), name, fill="#23332f", font=font)
        y += 30
        board.paste(image, (0, y))
        y += image.height
    board.save(path)


def compare(service, source, holdout, out):
    engine = service.shapers["phase102"]
    with Image.open(BytesIO(base64.b64decode(holdout["working_png"]))) as query:
        observations = derive(query, holdout["analysis"], engine)
    targets = {r["index"]: r for r in observations if r["state"] == "accepted" and acceptable(r)}
    known = {r["character"] for r in source["samples"]}
    original = holdout["analysis"]["text"]
    other = "春の便りを届けます。\n湖のそばで、ぱっと花が咲いた。\nガギグゲゴ、パピプペポ、ばびぶべぼ、ぱぴぷぺぽ。"
    # Fixed frames, one size, common pen and equal sheet dimensions for visual and geometry checks.
    settings = {"paper": "A5", "layout_mode": "fixed", "size": 7.5, "letter_gap": 0.5,
                "phrase_gap": 0, "variation": 0, "ruling": "none", "parser": "off"}
    rows, accent_rows, data = [], [], {}
    baseline = None
    for mode in ("baseline", "hierarchical", "parts", "transfer", "hybrid", "hybrid-selective", "hybrid-unguarded"):
        cfg = settings | {"glyph_engine": "phase312" if mode == "baseline" else "phase102",
                          "legacy_method": "hybrid" if mode == "hybrid-unguarded" else mode,
                          "legacy_guard": 0 if mode.endswith("-unguarded") else 1}
        current = service.normalize({"text": original + "\n" + other, "settings": cfg, "writer_profiles": [source]})
        preview = service.run(current, 0, "preview", noop, noop)
        glyphs = preview["document"]["glyphs"]
        if baseline is None:
            baseline = glyphs
        seen, unseen, changed, origin_diff, marks, fallback = [], [], 0, 0, 0, 0
        failures = {}
        distance_by_glyph = []
        for i, (a, b) in enumerate(zip(baseline, glyphs, strict=True)):
            assert a["index"] == b["index"] and a["character"] == b["character"]
            origin_diff = max(origin_diff, np.linalg.norm(np.asarray(a["placement"]["origin_mm"]) - b["placement"]["origin_mm"]))
            p, q = geometry(a), geometry(b)
            study = b.get("source_study", {})
            if study.get("fallback"):
                fallback += 1
                failures.setdefault(study["fallback"], []).append(b["character"])
            if p and q and len(p) == len(q):
                delta = new_quality_issues(quality_signature(p), quality_signature(q))
                changed += bool(delta["changed_crossings"] or delta["lost_connections"])
            target = targets.get(i)
            if target and target["character"] == b["character"] and q:
                distance = ink_distance([c * CELL / 100 for c in q], target)
                is_seen = b["character"] in known
                (seen if is_seen else unseen).append(distance)
                distance_by_glyph.append({"character": b["character"], "seen": is_seen, "distance": round(distance, 4)})
            ch = b["character"]
            split = variant_of(ch, engine.glyphs) if ch in engine.glyphs else None
            if split and len(q) == len(engine.glyphs[ch].strokes):
                marks += int(marks_clear(q, split[2]))
        data[mode] = {
            "seen_count": len(seen), "unseen_count": len(unseen),
            "seen_ink_distance": round(float(np.mean(seen)), 4) if seen else None,
            "unseen_ink_distance": round(float(np.mean(unseen)), 4) if unseen else None,
            "marks_with_clearance": marks, "glyphs_with_changed_crossings_or_lost_contacts": changed,
            "max_origin_diff_mm": float(origin_diff), "fallback_count": fallback, "fallback_characters": failures,
            "per_glyph": distance_by_glyph,
        }
        image = Image.open(BytesIO(base64.b64decode(preview["image"].split(",", 1)[1]))).convert("RGB")
        rows.append((mode, image.crop((40, 70, image.width - 28, 320))))
        if mode in {"baseline", "transfer", "hybrid-selective", "hybrid-unguarded"}:
            accent_rows.append((mode, image.crop((40, 322, image.width - 28, 476))))
    grid(rows, out / "fixed-layout.png")
    grid(accent_rows, out / "kana-marks.png")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("runs/phase3.0/sources"))
    parser.add_argument("--out", type=Path, default=Path("runs/phase10.2/evaluation"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.sources / "manifest.json").read_text())
    service = Service("phase50.toml")
    try:
        training, profile = build_sample(service, args.sources, manifest, args.out, "50", 0)
        holdout, held_profile = build_sample(service, args.sources, manifest, args.out, "61", 0)
        data = compare(service, profile, holdout, args.out)
        result = {"corpus": "JaWildText / Apache-2.0", "writer": manifest["pages"]["50"]["writer"],
                  "train_page": "50", "holdout_page": "61",
                  "train_accepted": len(profile["samples"]), "train_total": len(training["analysis"]["regions"]),
                  "holdout_accepted": len(held_profile["samples"]), "holdout_total": len(holdout["analysis"]["regions"]),
                  "train_raw_edit_distance": training["analysis"]["raw_edit_distance_to_prompt"],
                  "holdout_raw_edit_distance": holdout["analysis"]["raw_edit_distance_to_prompt"],
                  "model": service.shapers["phase102"].asset_ids, "methods": data}
        (args.out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    finally:
        service.close()


if __name__ == "__main__":
    main()
