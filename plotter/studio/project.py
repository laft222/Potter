"""Validate portable Studio projects and separately versioned glyph edits."""

import base64
import binascii
import math
import re
from io import BytesIO

from PIL import Image

from ..phase102 import DEFAULTS as LEGACY_DEFAULTS, KNOBS, MODES as LEGACY_METHODS
from ..phase103 import OBJECTIVES
from ..phase90.glyphs import SOURCES
from ..phase90.spacing import MODES

SCHEMA = "potter-studio-project/1"
MAX_GLYPH_SEGMENTS = 2304  # Allow dense Research Lab curves without refitting.
IMPORT_SOURCE_KEYS = (
    "name", "attribution", "source", "license", "license_url",
    "trajectory_origin", "usage", "model_sha256",
)
STYLES = ("neat", "fluent", "quick")
GLYPH_ENGINES = {
    "phase312": "Phase 3.12（従来）", "phase70": "Phase 7.0（熟練・試験）",
    "phase80": "Phase 8.0（運筆・試験）",
    "phase81": "Phase 8.1（非等速・試験）",
    "phase100": "Phase 10.0（実測・ニューラル試験）",
    "phase90": "Phase 9.0（空間構成・試験）",
    "phase102": "Phase 10.2（筆跡統合）",
}
PAPERS = {
    "A4": (210, 297),
    "A5": (148, 210),
    "letter": (180, 250),
    "postcard": (100, 148),
}
TEMPLATES = {
    "letter": {
        "name": "手紙",
        "text": "お元気でお過ごしでしょうか。\nいつもお世話になっております。\nまたお会いできることを楽しみにしています。",
        "paper": "A5",
        "style": "fluent",
    },
    "thanks": {
        "name": "お礼状",
        "text": "先日はありがとうございました。\n温かいお心遣いに心より感謝申し上げます。\nこれからもよろしくお願いします。",
        "paper": "letter",
        "style": "neat",
    },
    "memo": {
        "name": "日常メモ",
        "text": "買い物メモ\n牛乳、食パン、卵。\n明日の朝、駅で待ち合わせ。",
        "paper": "postcard",
        "style": "quick",
    },
}
OPTIONS = {
    "template": (*TEMPLATES, "blank"),
    "paper": (*PAPERS, "custom"),
    "direction": ("horizontal", "vertical"),
    "style": STYLES,
    "glyph_engine": tuple(GLYPH_ENGINES),
    "shape_mode": ("dynamic", "fixed"),
    "layout_mode": ("auto", *MODES),
    "glyph_source": tuple(SOURCES),
    "phase100_method": ("direct", "vector", "content", "neural"),
    "phase100_writer": ("lod-1", "lod-2", "japanese-native1", "japanese-learner1"),
    "phase100_variant": ("0", "1", "2"),
    "phase100_ink": ("uniform", "motion"),
    "legacy_method": tuple(LEGACY_METHODS),
    "legacy_objective": tuple(OBJECTIVES),
    "legacy_shape_writer": ("0", "1"),
    "legacy_space_writer": ("0", "1"),
    "ruling": ("none", "lines", "grid"),
    "parser": ("light", "off", "ginza"),
    "pen": ("oil", "gel"),
}
LIMITS = {
    "width": (60, 420),
    "height": (60, 420),
    "top": (2, 95),
    "right": (2, 95),
    "bottom": (2, 95),
    "left": (2, 95),
    "size": (3, 28),
    "letter_gap": (0, 9),
    "line_gap": (0.5, 20),
    "phrase_gap": (0, 6),
    "neatness": (0, 2),
    "slant": (-24, 24),
    "simplification": (0, 0.24),
    "variation": (0, 0.24),
    "kanji_scale": (0.7, 1.3),
    "kana_scale": (0.7, 1.3),
    "seed": (0, 2**31 - 1),
    "width_mm": (0.12, 1.2),
    "pressure": (0.45, 1.65),
    "draw_speed": (12, 110),
    "air_speed": (35, 300),
    "sweep": (0.45, 1.7),
    "stop": (0.45, 1.7),
    "hook": (0.45, 1.7),
    "lift": (0.55, 1.55),
    **dict.fromkeys(KNOBS, (0, 1)),
}
PATTERN = re.compile(r"data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/=]+)")
HEX = re.compile(r"#[\da-fA-F]{6}")


def number(value, lo, hi, name):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not lo <= value <= hi
    ):
        raise ValueError(f"{name} は {lo}〜{hi} の数値を指定してください。")
    return value


def glyph_edit(value):
    if not isinstance(value, dict):
        raise TypeError("字形の修正データが不正です。")
    alt = value.get("alt", "hand")
    if alt not in ("hand", "reference", "baseline", *STYLES):
        raise ValueError("代替字形が不正です。")
    result = {"alt": alt}
    if "strokes" not in value:
        return result
    strokes = value["strokes"]
    if not isinstance(strokes, list) or len(strokes) > 64:
        raise ValueError("1文字の筆画を64本まで指定できます。")
    total = 0
    normalized = []
    for item in strokes:
        curves = item.get("cubics") if isinstance(item, dict) else None
        if not isinstance(curves, list) or not curves:
            raise ValueError("筆画にはBézier曲線が必要です。")
        total += len(curves)
        if total > MAX_GLYPH_SEGMENTS:
            raise ValueError("1文字の曲線数が上限を超えました。")
        out = []
        for curve in curves:
            if not isinstance(curve, list) or len(curve) != 4:
                raise ValueError("Bézier曲線は4点で指定してください。")
            segment = []
            for point in curve:
                if not isinstance(point, list) or len(point) != 2:
                    raise ValueError("制御点にはXY座標が必要です。")
                segment.append(
                    [round(number(coord, -260, 360, "座標"), 5) for coord in point]
                )
            if out and math.dist(out[-1][-1], segment[0]) > 0.0001:
                raise ValueError("一つの筆画の曲線端点がつながっていません。")
            out.append(segment)
        component = item.get("component", "")
        part = item.get("part", 0)
        if (
            not isinstance(component, str)
            or len(component) > 24
            or type(part) is not int
            or not 0 <= part <= 64
        ):
            raise ValueError("筆画の部品名または部品番号が不正です。")
        normalized.append({"cubics": out, "component": component, "part": part})
    result["strokes"] = normalized
    return result


def background_image(value):
    match = (
        PATTERN.fullmatch(value)
        if isinstance(value, str) and len(value) <= 2_800_000
        else None
    )
    if match is None:
        raise ValueError("背景は2 MB以下のPNG・JPEG・WebPを指定してください。")
    expected = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}[match[1]]
    try:
        with Image.open(BytesIO(base64.b64decode(match[2], validate=True))) as image:
            if image.format != expected or image.width * image.height > 12_000_000:
                raise ValueError("背景画像の形式または寸法が不正です。")
            return image.convert("RGBA")
    except (OSError, binascii.Error, Image.DecompressionBombError) as exc:
        raise ValueError("背景画像を開けません。") from exc


def edit_map(values, occurrence, limit):
    if not isinstance(values, dict) or len(values) > 512:
        raise ValueError("修正字形の件数が上限を超えました。")
    result = {}
    for key, value in values.items():
        if not isinstance(key, str) or (not occurrence and len(key) != 1):
            raise ValueError("修正する文字の指定が不正です。")
        result[key] = glyph_edit(value)
        if occurrence:
            if (
                not key.isascii()
                or not key.isdecimal()
                or len(key) > 4
                or int(key) >= limit
            ):
                raise ValueError("出現位置の指定が不正です。")
            char = value.get("character")
            if not isinstance(char, str) or len(char) != 1:
                raise ValueError("修正した文字のラベルが不正です。")
            result[key]["character"] = char
    return result


def placement_map(values, limit):
    if not isinstance(values, dict) or len(values) > 512:
        raise ValueError("個別配置は512文字までです。")
    out = {}
    for key, entry in values.items():
        if (not isinstance(key, str) or not key.isascii() or not key.isdecimal()
            or len(key) > 4 or int(key) >= limit or not isinstance(entry, dict)):
            raise ValueError("個別配置の出現位置が不正です。")
        char, xy = entry.get("character"), entry.get("xy_mm")
        if (
            not isinstance(char, str) or len(char) != 1 or 0xD800 <= ord(char) <= 0xDFFF
            or not isinstance(xy, list) or len(xy) != 2
        ):
            raise ValueError("個別配置には文字とXY座標が必要です。")
        for value in xy:
            number(value, -12, 12, "配置の移動量")
        out[str(int(key))] = {"character": char, "xy_mm": xy}
    return out


def project(raw, defaults, max_text, *, check_background=True):
    if not isinstance(raw, dict) or raw.get("schema", SCHEMA) != SCHEMA:
        raise ValueError("Plotter Studioのプロジェクト形式ではありません。")
    text = raw.get("text", "")
    if (
        not isinstance(text, str)
        or len(text) > max_text
        or any(0xD800 <= ord(c) <= 0xDFFF for c in text)
    ):
        raise ValueError(f"本文は{max_text}文字まで入力できます。")
    source = raw.get("settings", {})
    if not isinstance(source, dict):
        raise TypeError("設定が不正です。")
    base = {"glyph_engine": "phase312", "lift": 1.0, "shape_mode": "dynamic",
            "layout_mode": "auto", "glyph_source": "integrated",
            "phase100_method": "direct", "phase100_writer": "lod-1",
            "phase100_variant": "0", "phase100_ink": "uniform", **LEGACY_DEFAULTS, **defaults}
    settings = base | {key: source[key] for key in base.keys() & source.keys()}
    for key, values in OPTIONS.items():
        if settings[key] not in values:
            raise ValueError(f"{key} の設定値が不正です。")
    for key, limits in LIMITS.items():
        number(settings[key], *limits, key)
    if (
        type(settings["seed"]) is not int
        or not isinstance(settings["color"], str)
        or not HEX.fullmatch(settings["color"])
    ):
        raise ValueError("シードまたは文字色が不正です。")
    if settings["paper"] in PAPERS:
        settings["width"], settings["height"] = PAPERS[settings["paper"]]
    room = min(
        settings["width"] - settings["left"] - settings["right"],
        settings["height"] - settings["top"] - settings["bottom"],
    )
    if room < settings["size"] * 1.3:
        raise ValueError(
            "余白の内側に文字を配置できません。用紙寸法・余白・文字サイズを確認してください。"
        )
    bg = raw.get("background")
    if bg is not None and check_background:
        background_image(bg)
    imported = raw.get("imported_glyphs")
    if imported is not None:
        if (
            not isinstance(imported, dict)
            or imported.get("format") != "mixed-script-stroke-document"
            or not isinstance(imported.get("document_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", imported["document_sha256"])
            or any(not isinstance(imported[k], str) or len(imported[k]) > 1024
                   or any(ord(ch) < 32 or 0xD800 <= ord(ch) <= 0xDFFF for ch in imported[k])
                   for k in IMPORT_SOURCE_KEYS if k in imported)
        ):
            raise ValueError("読み込んだ字形の出典情報が不正です。")
        imported = {k: imported[k] for k in ("format", "document_sha256", *IMPORT_SOURCE_KEYS) if k in imported}
    return {
        "schema": SCHEMA,
        **({"imported_glyphs": imported} if imported is not None else {}),
        "text": text,
        "settings": settings,
        "background": bg,
        "occurrences": edit_map(raw.get("occurrences", {}), True, max_text),
        "library": edit_map(raw.get("library", {}), False, max_text),
        "placements": placement_map(raw.get("placements", {}), max_text),
    }
