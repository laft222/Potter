"""Local review drafts are separate from the frozen audit and training inputs."""

import re
from functools import lru_cache
from threading import Lock

from ..data import read_json, write_json
from .corpus import Page
from .extract import case
from .visuals import montage, png

CASE_ID = r"[0-9]{1,4}-[0-9]{1,4}"


class ReviewConflict(ValueError):
    pass


def validate(payload, base, current):
    character = payload.get("character")
    if (
        not isinstance(character, str)
        or len(character) != 1
        or not character.isprintable()
        or character.isspace()
    ):
        raise ValueError("文字ラベルを1文字入力してください")
    box = payload.get("box")
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(type(x) is not int for x in box)
    ):
        raise ValueError("切り出し枠には整数座標が必要です")
    x0, y0, x1, y1 = box
    w, h = base["page_size"]
    if not (
        0 <= x0 < x1 <= w
        and 0 <= y0 < y1 <= h
        and 2 <= x1 - x0 <= 512
        and 2 <= y1 - y0 <= 512
    ):
        raise ValueError("切り出し枠を補正画像内の2〜512 pxに収めてください")
    matches = payload.get("matches", {})
    strokes = payload.get("strokes", [])
    confirm = payload.get("confirmed", False)
    if type(confirm) is not bool:
        raise ValueError("確認状態が不正です")
    if not isinstance(matches, dict) or len(matches) > 64:
        raise ValueError("対応表が不正です")
    for stroke, route in matches.items():
        if (
            not re.fullmatch(r"[1-9][0-9]?", stroke)
            or not isinstance(route, list)
            or len(route) > 100
            or any(type(r) is not int or r == 0 for r in route)
        ):
            raise ValueError("筆画と符号つき枝番号を指定してください")
    if not isinstance(strokes, list) or len(strokes) > 80:
        raise ValueError("参照ストロークは80本以内です")
    for line in strokes:
        if not isinstance(line, list) or len(line) < 2 or len(line) > 160:
            raise ValueError("参照筆画は2〜160点で指定してください")
        for p in line:
            if (
                not isinstance(p, list)
                or len(p) != 2
                or any(type(v) not in (int, float) for v in p)
                or not (0 <= p[0] <= x1 - x0 and 0 <= p[1] <= y1 - y0)
            ):
                raise ValueError("参照点が切り出し枠の外にあります")
    if confirm and not strokes:
        raise ValueError("確認済みにするには参照線を記入してください")
    if (box != current["box"] or character != current["character"]) and (
        matches or strokes
    ):
        raise ValueError(
            "枠・ラベル変更を先に保存してから新しい対応と参照線を指定してください"
        )
    return {
        "character": character,
        "box": box,
        "matches": matches,
        "strokes": strokes,
        "confirmed": confirm,
    }


class Workspace:
    def __init__(self, study):
        self.study = study
        self.lock = Lock()
        self.page = lru_cache(maxsize=2)(lambda key: Page(study, key))

    def load(self, key):
        if not isinstance(key, str) or not re.fullmatch(CASE_ID, key):
            raise ValueError("評価領域が不正です")
        base = read_json(self.study.out / "cases" / f"{key}.json")
        path = self.study.out / "reviews" / f"{key}.json"
        if path.is_file():
            stored = read_json(path)
            if stored["case"]["source_sha256"] == base["source_sha256"] and stored[
                "base_identity"
            ] == self.identity(base):
                return base, stored
        return base, {
            "revision": 0,
            "edits": {
                "character": base["character"],
                "box": base["box"],
                "matches": {},
                "strokes": [],
                "confirmed": False,
            },
            "case": base,
        }

    def identity(self, base):
        return {
            k: base[k]
            for k in (
                "source_sha256",
                "sample",
                "published_box",
                "published_character",
                "working_from_original",
            )
        }

    def save(self, payload):
        key = payload.get("id")
        with self.lock:
            base, current = self.load(key)
            if (
                type(payload.get("revision")) is not int
                or payload["revision"] != current["revision"]
            ):
                raise ReviewConflict(
                    "変更後のデータがあります。評価領域を選び直してください"
                )
            edits = validate(payload, base, current["edits"])
            page = self.page(base["page"])
            glyph = page.glyph(self.study, edits["character"])
            if any(int(i) > len(glyph.strokes) for i in edits["matches"]):
                raise ValueError("筆画番号が対象文字の画数を超えています")
            draft = case(
                self.study,
                page,
                int(key.split("-")[1]),
                page.analysis["regions"][int(key.split("-")[1])],
                base["category"],
                glyph,
                edits,
            )
            result = {
                "base_identity": self.identity(base),
                "revision": current["revision"] + 1,
                "edits": edits,
                "case": draft,
            }
            write_json(self.study.out / "reviews" / f"{key}.json", result)
        return result

    def image(self, key):
        _, stored = self.load(key)
        return png(montage(stored["case"]))
