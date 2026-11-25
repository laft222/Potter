"""Review a character region without updating frozen OCR or experimental results."""

import re
from functools import lru_cache
from threading import Lock

from ..data import Reference, read_json, write_json
from ..phase24.ocr import normalize
from ..phase31.corpus import Page
from ..phase31.service import ReviewConflict
from .teacher import compare_teacher

CASE_ID = r"[0-9]{1,4}-(?:[0-9]{1,3}|i)-[0-9]{1,4}(?:-[0-9]{1,4})?"


def validate_review(payload, size):
    char = payload.get("character")
    if not isinstance(char, str) or len(normalize(char)) != 1 or not char.isprintable():
        raise ValueError("原稿に見える文字を1文字指定してください")
    box = payload.get("box")
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(type(x) is not int for x in box)
    ):
        raise ValueError("補正画像上の整数座標を4つ指定してください")
    x, y, r, b = box
    if not (
        0 <= x < r <= size[0]
        and 0 <= y < b <= size[1]
        and 2 <= r - x <= 512
        and 2 <= b - y <= 512
    ):
        raise ValueError("画像内の一文字の範囲を指定してください（最大512 px）")
    confirmed = payload.get("confirmed")
    if type(confirmed) is not bool:
        raise ValueError("人手確認の状態を指定してください")
    return {"character": normalize(char), "box": box, "confirmed": confirmed}


class Workspace:
    def __init__(self, study):
        self.study = study
        self.lock = Lock()
        self.page = lru_cache(maxsize=2)(lambda key: Page(study.audit, key))

    def record(self, key):
        if not isinstance(key, str) or not re.fullmatch(CASE_ID, key):
            raise ValueError("文字領域IDが不正です")
        entry = read_json(self.study.out / "cases" / f"{key}.json")
        path = self.study.out / "reviews" / f"{key}.json"
        review = read_json(path) if path.is_file() else None
        if review and review.get("source_sha256") != entry["source_sha256"]:
            review = None
        return entry, review

    def load(self, key):
        entry, review = self.record(key)
        if review:
            entry["methods"]["G"] = {
                "char": review["character"],
                "box": review["box"],
                "status": "confirmed" if review["confirmed"] else "draft",
            }
            if review["confirmed"]:
                entry["teacher_box"] = review["box"]
                entry["teacher"] = review["teacher"]
        return {
            "case": entry,
            "review": review,
            "revision": review["revision"] if review else 0,
        }

    def save(self, payload):
        key = payload.get("id")
        with self.lock:
            entry, old = self.record(key)
            if type(payload.get("revision")) is not int or payload["revision"] != (
                old["revision"] if old else 0
            ):
                raise ReviewConflict(
                    "この文字領域には新しいレビューがあります。選び直してください"
                )
            if entry["expected"] is None:
                raise ValueError("まず公開転記側の対象文字を選んでください")
            edit = validate_review(payload, entry["page_size"])
            teacher = {}
            if edit["confirmed"]:
                page = self.page(entry["page"])
                tokens = {
                    **entry["methods"],
                    "G": {"char": edit["character"], "box": edit["box"]},
                }
                with Reference(self.study.audit.reference) as ref:
                    teacher = compare_teacher(
                        page, ref, {**entry, "teacher_box": edit["box"]}, tokens
                    )
            result = {
                **edit,
                "id": key,
                "source_sha256": entry["source_sha256"],
                "revision": (old["revision"] if old else 0) + 1,
                "teacher": teacher,
            }
            write_json(self.study.out / "reviews" / f"{key}.json", result)
        return self.load(key)
