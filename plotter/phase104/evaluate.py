"""Score real, registered evaluation sheets without putting them into training."""

import argparse
from base64 import b64decode, b64encode
from io import BytesIO
import json
from pathlib import Path
from statistics import mean

from PIL import Image

from ..geometry import CELL
from ..phase24.estimate import derive
from ..phase24.model import ink_distance
from ..phase28.quality import acceptable
from ..phase102.evaluate import geometry, noop
from ..phase102.profiles import PROFILE, document_digest
from ..studio.service import Service
from . import MILESTONES, checked_page
from .sheets import scan


def stage_profile(profile, stage, allowed):
    docs = profile.get("documents") or [profile["source"]]
    keep = [i for i, doc in enumerate(docs)
            if (sheet := doc.get("sheet")) and sheet["id"] in allowed and sheet["stage"] <= stage]
    if not keep:
        return None
    documents = [docs[i] for i in keep]
    samples = [r | {"document": keep.index(r.get("document", 0))}
               for r in profile["samples"] if r.get("document", 0) in keep]
    if len(samples) < 3:
        return None
    source = {k: v for k, v in profile["source"].items() if k != "sheet"}
    if len(keep) == 1:
        samples = [{k: v for k, v in r.items() if k != "document"} for r in samples]
        source.update(documents[0])
        return {"schema": PROFILE, "source": source, "samples": samples, "gap": None}
    source["image_sha256"] = document_digest([d["image_sha256"] for d in documents])
    return {"schema": PROFILE, "source": source, "documents": documents, "samples": samples, "gap": None}


def evaluate(service, plan, profile, photo, corners):
    engine = service.shapers["phase102"]
    pages = [checked_page(p) for p in plan["pages"]]
    held = [p for p in pages if p["holdout"]]
    if len(held) != 1 or plan.get("active"):
        raise ValueError("通常の学習計画と一つの評価用紙を指定してください。")
    for n in (value for value in MILESTONES if value <= plan["budget"]):
        count = sum(len(row["text"]) for p in pages if not p["holdout"] and p["stage"] <= n for row in p["rows"])
        if count != n:
            raise ValueError("段階の学習ページが欠けています。元の計画JSONを指定してください。")
    profile = engine.profile(profile)
    audit = scan(engine.reference, {"sheet": held[0], "image": b64encode(photo).decode(),
                 "corners": corners, "name": "Private evaluation", "license": "local evaluation"},
                 evaluation=True)
    docs = profile.get("documents") or [profile["source"]]
    if audit["analysis"]["source"]["image_sha256"] in {d["image_sha256"] for d in docs}:
        raise ValueError("評価画像が学習原稿と重複しています。")
    with Image.open(BytesIO(b64decode(audit["working_png"]))) as image:
        targets = {r["text_index"]: r for r in derive(image, audit["analysis"], engine)
                   if r["state"] == "accepted" and acceptable(r)}
    if not targets:
        raise ValueError("評価用紙に採用基準を満たす領域がありません。")
    result = []
    for stage in (n for n in MILESTONES if n <= plan["budget"]):
        allowed = {p["id"] for p in pages if not p["holdout"] and p["stage"] <= stage}
        subset = stage_profile(profile, stage, allowed)
        registered = {d["sheet"]["id"] for d in docs if "sheet" in d}
        if not subset or not allowed <= registered:
            result.append({"budget": stage, "state": "incomplete", "registered_pages": len(allowed & registered),
                           "required_pages": len(allowed)})
            continue
        model = service.normalize({"text": audit["analysis"]["text"], "writer_profiles": [subset], "settings": {
            "glyph_engine": "phase102", "legacy_objective": "personal", "layout_mode": "fixed",
            "paper": "A4", "size": 8, "ruling": "none", "variation": 0,
        }})
        seen = {r["character"] for r in subset["samples"]}
        metrics = {"seen": [], "unseen": []}
        for page in service.pages(model, noop)[1][0]:
            for glyph in page["glyphs"]:
                target = targets.get(glyph["index"])
                paths = geometry(glyph)
                if target and paths and glyph["character"] == target["character"]:
                    metrics["seen" if glyph["character"] in seen else "unseen"].append(
                        float(ink_distance([path * CELL / 100 for path in paths], target))
                    )
        result.append({"budget": stage, "state": "scored", "accepted_training": len(subset["samples"]),
                       **{k: {"count": len(v), "mean_ink_distance": mean(v) if v else None} for k, v in metrics.items()}})
    return {"measurement": "static image skeleton distance", "accepted_evaluation": len(targets), "stages": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--profile", type=int, choices=(0, 1), default=0)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--corners", required=True, help="JSON list of four normalized XY pairs, TL, TR, BR, BL")
    args = parser.parse_args()
    service = Service("phase50.toml")
    try:
        result = evaluate(service, json.loads(args.plan.read_text()),
                          json.loads(args.project.read_text())["writer_profiles"][args.profile],
                          args.photo.read_bytes(), json.loads(args.corners))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        service.close()


if __name__ == "__main__":
    main()
