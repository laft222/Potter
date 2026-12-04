"""Stageable writer practice sheets and registered image intake."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from heapq import heapify, heappop, heappush
from importlib.resources import files
from itertools import chain
from math import atan2, log1p, pi

from ..phase28.tree import ROLES_KVG, tree

MILESTONES = (300, 500, 750, 1000)
COLS, ROWS = 12, 6
WIDTH, HEIGHT = 210, 297
GRID = (15, 58, 195, 232)
HIRA = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽぁぃぅぇぉっゃゅょゎゐゑゔ"
KATA = "".join(chr(ord(c) + 0x60) for c in HIRA) + "ヵヶー"
ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
SYMBOLS = "、。！？「」・（）％＋−＝／："
HOLDOUT = ("吟脈岬倫摩迅", "春の庭には花が咲く。")
SENTENCES = (
    ("庭の花が咲いた。", "お便りありがとう。", "駅まで歩きます。"),
    ("午後に電話します。", "早めに家を出ました。", "雨が止みました。"),
    ("温かいお茶をどうぞ。", "窓を開けて風を通す。", "近くの店で本を買う。"),
    ("海辺の道を散歩する。", "明日の予定を確認する。", "新しい靴で出かける。"),
)
REPEATS = ("あがぱの木水永心", "きぎはばぱ手日間", "アガパ水木国風", "ぺぽぴぱ花道林")


def batches(text):
    return [text[i:i + COLS] for i in range(0, len(text), COLS)]


def features(glyph):
    if not glyph.strokes:
        return frozenset()
    result = set()
    nodes = tree(glyph)
    for node in nodes:
        if node.kind == "component" and node.element:
            role = ROLES_KVG.get(node.tag, node.tag or "unmarked")
            result.update((("part", node.element), ("role", node.element + "/" + role)))
    for stroke in glyph.strokes:
        d = stroke.cubics[-1, 3] - stroke.cubics[0, 0]
        angle = int(round(4 * atan2(d[1], d[0]) / pi)) % 8
        tag = stroke.kind or "untagged"
        result.update((("stroke", tag), ("motion", f"{tag}/{angle}/{min(len(stroke.cubics), 4)}")))
    return frozenset(result)


@lru_cache(maxsize=4)
def inventory(reference):
    return {
        c: features(reference.read(c)) for c in files(__package__).joinpath("joyo.txt").read_text().strip()
        if reference.has(c)
    }


def tags_for(reference, pool, char):
    if char in pool:
        return pool[char]
    return features(reference.read(char)) if reference.has(char) else ()


def greedy(pool, counts, excluded):
    frequency = Counter(chain.from_iterable(pool.values()))

    def gain(c):
        return sum((1 + log1p(frequency[tag])) / (1 + counts[tag]) ** 2
                   for tag in sorted(pool[c]))

    heap = [(-gain(c), c) for c in pool if c not in excluded]
    heapify(heap)
    while heap:
        _, c = heappop(heap)
        rank = -gain(c), c
        if heap and heap[0] < rank:
            heappush(heap, rank)
            continue
        yield c


def coverage(pool, counts):
    universe = defaultdict(set)
    for family, value in set(chain.from_iterable(pool.values())):
        universe[family].add(value)
    return {family: {"covered": sum(counts[family, tag] > 0 for tag in tags), "total": len(tags),
                     "repeated": sum(counts[family, tag] > 1 for tag in tags)}
            for family, tags in sorted(universe.items())}


def make_plan(reference, budget, observed=(), check=lambda: None):
    lower, upper = (1, 1000 - len(observed)) if observed else (300, 1000)
    if type(budget) is not int or not lower <= budget <= upper:
        if observed:
            raise ValueError(f"追加できる原稿は残り{upper}字です。")
        raise ValueError("学習原稿は300〜1,000字で指定してください。")
    pool = inventory(reference)
    if not pool:
        raise ValueError("KanjiVGの常用漢字データがありません。")
    counts = Counter(tag for c in observed for tag in tags_for(reference, pool, c))
    unique = set()
    pages, stages = [], []
    checkpoints = sorted({n for n in MILESTONES if n <= budget} | {budget})
    previous = 0
    for stage, limit in enumerate(checkpoints):
        check()
        rows = []

        def append(kind, values):
            for line in values:
                rows.append({"kind": kind, "text": line})
                unique.update(line)
                counts.update(tag for c in line for tag in tags_for(reference, pool, c))

        if stage == 0 and not observed:
            append("cells", batches(HIRA + KATA + ALNUM + SYMBOLS))
        reserved = sum(len(r["text"]) for r in rows)
        repeat, sentences = REPEATS[stage], SENTENCES[stage]
        if limit - previous - reserved >= len(repeat) + sum(map(len, sentences)):
            append("cells", [repeat])
            append("flow", sentences)
        remaining = limit - previous - sum(len(row["text"]) for row in rows)
        candidates = greedy(pool, counts, set(HOLDOUT[0]) | unique)
        selected = []
        for _ in range(remaining):
            check()
            c = next(candidates)
            selected.append(c)
            counts.update(pool[c])
        # Selection already accounted for these features.
        rows.extend({"kind": "cells", "text": line} for line in batches("".join(selected)))
        unique.update(selected)
        for i in range(0, len(rows), ROWS):
            add_page(pages, rows[i:i + ROWS], limit, False)
        stages.append({"budget": limit, "distinct": len(unique), "coverage": coverage(pool, counts)})
        previous = limit
    add_page(pages, [{"kind": "cells", "text": HOLDOUT[0]}, {"kind": "flow", "text": HOLDOUT[1]}], budget, True)
    return {"budget": budget, "active": bool(observed), "pages": pages, "stages": stages}


def add_page(pages, rows, stage, holdout):
    number = len(pages) + 1
    fingerprint = sha256(repr((number, rows, stage, holdout)).encode()).hexdigest()[:12]
    pages.append({"id": fingerprint, "number": number, "rows": rows, "stage": stage, "holdout": holdout})


def checked_page(raw):
    if not isinstance(raw, dict):
        raise ValueError("学習原稿のページを選んでください。")
    n, rows, stage, held = (raw.get(key) for key in ("number", "rows", "stage", "holdout"))
    if (type(n) is not int or not 1 <= n <= 32 or type(stage) is not int or not 1 <= stage <= 1000
            or type(held) is not bool or not isinstance(rows, list) or not 1 <= len(rows) <= ROWS):
        raise ValueError("学習原稿のページが不正です。")
    cleaned = []
    for row in rows:
        if not isinstance(row, dict) or row.get("kind") not in ("cells", "flow"):
            raise ValueError("学習原稿の行が不正です。")
        text = row.get("text")
        if not isinstance(text, str) or not 1 <= len(text) <= COLS or any(
            c.isspace() or not c.isprintable() or 0xD800 <= ord(c) <= 0xDFFF for c in text
        ):
            raise ValueError("練習文字が不正です。")
        cleaned.append({"kind": row["kind"], "text": text})
    checked = [None] * (n - 1)
    add_page(checked, cleaned, stage, held)
    if checked[-1]["id"] != raw.get("id"):
        raise ValueError("ページ番号と転記が一致しません。")
    return checked[-1]
