"""Studio jobs for the learning-sheet workflow."""

from collections import Counter

from . import MILESTONES, coverage, inventory, make_plan, tags_for
from .sheets import printable, scan

OPERATIONS = {"sheet-plan", "sheet-pdf", "sheet-scan", "sheet-coverage"}


def run(engine, operation, payload, update, check):
    if engine is None or not isinstance(payload, dict):
        raise ValueError("この環境では学習原稿を利用できません。")
    reference = engine.reference
    if operation == "sheet-pdf":
        update(10, "A4の見本・記入ページを作成")
        return printable(reference, payload.get("pages"), check), "application/pdf", "potter-training-S10.4.pdf"
    if operation == "sheet-scan":
        update(10, "撮影原稿を補正し、文字領域を照合")
        detector = engine.ocr if payload.get("ocr") and engine.capabilities()["ocr"] else None
        return scan(reference, payload, detector)
    given = payload.get("profile")
    profile = engine.profile(given) if given is not None else None
    update(10, "部品・配置・筆画の網羅率を集計")
    if operation == "sheet-plan":
        observed = [r["character"] for r in profile["samples"]] if profile else []
        return make_plan(reference, payload.get("budget"), observed, check)
    return collected(reference, profile)


def collected(reference, profile):
    if not profile:
        return []
    docs = profile.get("documents") or [profile["source"]]
    pool = inventory(reference)
    stages = sorted(set(MILESTONES) | {source["sheet"]["stage"] for source in docs if "sheet" in source})
    result = []
    for stage in stages:
        samples = [
            row["character"] for row in profile["samples"]
            if (sheet := docs[row.get("document", 0)].get("sheet")) and sheet["stage"] <= stage
        ]
        counts = Counter(tag for char in samples for tag in tags_for(reference, pool, char))
        result.append({"budget": stage, "accepted": len(samples), "distinct": len(set(samples)),
                       "coverage": coverage(pool, counts)})
    return result
