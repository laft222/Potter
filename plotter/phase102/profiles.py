"""Derive portable writer profiles from the existing image audit pipeline."""

from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from unicodedata import normalize
from subprocess import TimeoutExpired

import numpy as np
from PIL import Image

from ..data import digest
from ..phase24.estimate import derive
from ..phase24.model import layout
from ..phase24.ocr import analyze
from ..phase24.service import image_bytes, png64
from ..phase28.quality import acceptable

PROFILE = "potter-writer-observations/1"
MAX_SAMPLES = 90


def checked_label(value, limit, title):
    if not isinstance(value, str) or len(value) > limit or not value.strip():
        raise ValueError(f"{title}を確認してください。")
    if any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in value):
        raise ValueError(f"{title}に無効な文字があります。")
    return value.strip()


def field(value, shape, maximum):
    data = np.asarray(value, dtype=float)
    if data.shape != shape or not np.isfinite(data).all() or np.max(np.abs(data)) > maximum:
        raise ValueError("筆跡プロフィールの変位が不正です。")
    return data.tolist()


def normalize_profile(raw, glyphs):
    if not isinstance(raw, dict) or raw.get("schema") != PROFILE:
        raise ValueError("Studioの筆跡プロフィールを指定してください。")
    source = raw.get("source")
    if not isinstance(source, dict):
        raise ValueError("筆跡プロフィールの出典を確認してください。")
    provenance = {key: checked_label(source.get(key), limit, key) for key, limit in (
        ("name", 80), ("license", 200), ("image_sha256", 64), ("labels", 32), ("reference_sha256", 64),
    )}
    if any(len(provenance[key]) != 64 or set(provenance[key]) - set("0123456789abcdef")
           for key in ("image_sha256", "reference_sha256")):
        raise ValueError("原稿または基準のハッシュが不正です。")
    provenance["trajectory_origin"] = "estimated_from_static_image"
    samples = raw.get("samples")
    if not isinstance(samples, list) or not 3 <= len(samples) <= MAX_SAMPLES:
        raise ValueError(f"筆跡プロフィールには3〜{MAX_SAMPLES}件の見本が必要です。")
    result = []
    for row in samples:
        if not isinstance(row, dict):
            raise ValueError("見本の形式が不正です。")
        c = row.get("character")
        if not isinstance(c, str) or len(c) != 1 or c not in glyphs or c.isspace():
            raise ValueError("見本の文字を確認してください。")
        confidence = float(row.get("confidence", 0))
        if not 0.27 <= confidence <= 1:
            raise ValueError("見本の信頼度が不正です。")
        result.append({
            "character": c, "confidence": confidence,
            "global": field(row.get("global"), (6,), 120),
            "local": field(row.get("local"), (len(glyphs[c].strokes), 12), 120),
        })
    gap = raw.get("gap")
    if gap is not None:
        gap = float(gap)
        if not -1 <= gap <= 2:
            raise ValueError("原稿の字間が不正です。")
    return {"schema": PROFILE, "source": provenance, "samples": result, "gap": gap}


def read_image(payload, detector):
    raw = image_bytes(payload.get("image"))
    name = checked_label(payload.get("name"), 80, "プロフィール名")
    license_name = checked_label(payload.get("license"), 200, "原稿の利用条件")
    transcript = payload.get("transcript", "")
    if not isinstance(transcript, str) or len(transcript) > 300:
        raise ValueError("転記は300文字までです。")
    with NamedTemporaryFile(suffix=".png") as file:
        file.write(raw)
        file.flush()
        try:
            image, meta = analyze(file.name, detector, transcript=transcript or None)
        except (OSError, Image.DecompressionBombError, TimeoutExpired) as exc:
            raise ValueError("原稿画像を読み取れませんでした。") from exc
        meta["source"] = {"name": name, "license": license_name, "image_sha256": digest(Path(file.name)),
                          "labels": meta["labels"]}
    if not meta["regions"] or len(meta["regions"]) > MAX_SAMPLES:
        raise ValueError(f"文字領域が1〜{MAX_SAMPLES}件になるよう原稿を分けてください。")
    return {"analysis": {k: v for k, v in meta.items() if k != "ocr"}, "working_png": png64(image)}


def learn(payload, generator, check):
    meta = payload["analysis"]
    edits = payload.get("edits", {})
    if not isinstance(edits, dict) or len(edits) > MAX_SAMPLES:
        raise ValueError("文字ラベルと領域の修正を確認してください。")
    # Bound the submitted audit before running image or stroke operations.
    size = meta["preprocessing"]["working_size"]
    if not (len(size) == 2 and all(type(v) is int and 1 <= v <= 2700 for v in size)
            and 1 <= len(meta["regions"]) <= MAX_SAMPLES and len(meta["lines"]) <= MAX_SAMPLES):
        raise ValueError("原稿の画像サイズと領域数を確認してください。")
    with Image.open(BytesIO(image_bytes(payload["working_png"]))) as image:
        if tuple(image.size) != tuple(size) or image.format != "PNG":
            raise ValueError("補正画像と文字領域の寸法が一致しません。")
        for region in meta["regions"]:
            region["character"] = normalize("NFC", region["character"])
        check()
        rows = derive(image, meta, generator, edits=edits)
    use = []
    for row in rows:
        check()
        row["page"] = 0
        if row["state"] == "accepted" and acceptable(row):
            use.append(row)
        elif row["state"] == "accepted":
            row["state"] = "weak_ink_support"
    spacing = layout(use, [meta])
    source = meta["source"] | {"reference_sha256": generator.reference.source["archive_sha256"]}
    result = normalize_profile({
        "schema": PROFILE, "source": source,
        "samples": [{k: r[k] for k in ("character", "confidence", "global", "local")} for r in use],
        "gap": float(np.clip(spacing["ink_gap_over_kanji_height"], -1, 2)) if spacing["samples"]["gaps"] else None,
    }, generator.glyphs)
    return {
        "profile": result,
        "rows": [{k: r.get(k) for k in ("character", "state", "confidence")} for r in rows],
    }
