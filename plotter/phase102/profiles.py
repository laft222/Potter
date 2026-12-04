"""Derive portable writer profiles from the existing image audit pipeline."""

from hashlib import sha256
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
MAX_DOCUMENTS = 24
MAX_PROFILE_SAMPLES = 1000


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


def normalize_profile(raw, glyphs, *, allow_partial=False):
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
    sheet = sheet_source(source)
    if sheet:
        provenance["sheet"] = sheet
    documents = raw.get("documents")
    if documents is not None:
        if not isinstance(documents, list) or not 2 <= len(documents) <= MAX_DOCUMENTS:
            raise ValueError("同じ筆記者の原稿は24件まで結合できます。")
        documents = [document_source(value) for value in documents]
        hashes = [value["image_sha256"] for value in documents]
        sheets = [value["sheet"]["id"] for value in documents if "sheet" in value]
        if (len(set(hashes)) != len(hashes) or len(set(sheets)) != len(sheets)
                or provenance["image_sha256"] != document_digest(hashes)):
            raise ValueError("原稿が重複しているか、出典のハッシュが一致しません。")
    limit = min(MAX_PROFILE_SAMPLES, MAX_SAMPLES * (len(documents) if documents else 1))
    minimum = 1 if allow_partial and sheet and not documents else 3
    samples = raw.get("samples")
    if not isinstance(samples, list) or not minimum <= len(samples) <= limit:
        raise ValueError(f"筆跡プロフィールには{minimum}〜{limit}件の見本が必要です。")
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
        sample = {
            "character": c, "confidence": confidence,
            "global": field(row.get("global"), (6,), 120),
            "local": field(row.get("local"), (len(glyphs[c].strokes), 12), 120),
        }
        if documents:
            index = row.get("document")
            if type(index) is not int or not 0 <= index < len(documents):
                raise ValueError("見本の原稿番号が不正です。")
            sample["document"] = index
        result.append(sample)
    gap = raw.get("gap")
    if gap is not None:
        gap = float(gap)
        if not -1 <= gap <= 2:
            raise ValueError("原稿の字間が不正です。")
    output = {"schema": PROFILE, "source": provenance, "samples": result, "gap": gap}
    if documents:
        for index in range(len(documents)):
            if not (1 if documents[index].get("sheet") else 3) <= sum(row["document"] == index for row in result) <= MAX_SAMPLES:
                raise ValueError("原稿ごとの領域数を確認してください。")
        output["documents"] = documents
    return output


def document_source(value):
    if not isinstance(value, dict):
        raise ValueError("原稿の出典が不正です。")
    result = {key: checked_label(value.get(key), limit, key) for key, limit in (
        ("name", 80), ("license", 200), ("image_sha256", 64), ("labels", 32),
    )}
    checksum = result["image_sha256"]
    if len(checksum) != 64 or set(checksum) - set("0123456789abcdef"):
        raise ValueError("原稿のハッシュが不正です。")
    gap = value.get("gap")
    if gap is not None and (type(gap) not in (float, int) or not -1 <= gap <= 2):
        raise ValueError("原稿の字間が不正です。")
    sheet = sheet_source(value)
    return result | {"gap": gap} | ({"sheet": sheet} if sheet else {})


def sheet_source(source):
    sheet = source.get("sheet")
    if sheet is None:
        return None
    if not isinstance(sheet, dict):
        raise ValueError("学習原稿の出典が不正です。")
    identifier, stage = sheet.get("id"), sheet.get("stage")
    if (not isinstance(identifier, str) or len(identifier) != 12 or set(identifier) - set("0123456789abcdef")
            or type(stage) is not int or not 1 <= stage <= 1000):
        raise ValueError("学習原稿の出典が不正です。")
    return {"id": identifier, "stage": stage}


def document_digest(hashes):
    return sha256("".join(sorted(hashes)).encode("ascii")).hexdigest()


def merge_profiles(profiles, engine):
    if not 2 <= len(profiles) <= MAX_DOCUMENTS:
        raise ValueError("結合する原稿数を確認してください。")
    profiles = [engine.profile(p, allow_partial=True) for p in profiles]
    documents, samples = [], []
    for profile in profiles:
        folders = profile.get("documents") or [document_source(profile["source"] | {"gap": profile["gap"]})]
        for row in profile["samples"]:
            samples.append(row | {"document": len(documents) + row.get("document", 0)})
        documents.extend(folders)
    hashes = [row["image_sha256"] for row in documents]
    sheets = [row["sheet"]["id"] for row in documents if "sheet" in row]
    if len(set(hashes)) != len(hashes) or len(set(sheets)) != len(sheets):
        raise ValueError("この原稿はプロフィールに登録済みです。")
    gaps = [row["gap"] for row in documents if row["gap"] is not None]
    source = {k: v for k, v in profiles[0]["source"].items() if k != "sheet"} | {
        "image_sha256": document_digest(hashes),
        "labels": "merged",
    }
    if len({row["license"] for row in documents}) > 1:
        source["license"] = "原稿別の利用条件を参照"
    return engine.profile({"schema": PROFILE, "source": source, "documents": documents,
                           "samples": samples, "gap": float(np.median(gaps)) if gaps else None})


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
    if meta.get("sheet", {}).get("holdout"):
        raise ValueError("評価用紙は学習に登録できません。")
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
    samples = [{k: r[k] for k in ("character", "confidence", "global", "local")} for r in use]
    if source.get("sheet"):
        for row in samples:
            row["global"] = np.round(row["global"], 5).tolist()
            row["local"] = np.round(row["local"], 5).tolist()
    result = normalize_profile({
        "schema": PROFILE, "source": source,
        "samples": samples,
        "gap": float(np.clip(spacing["ink_gap_over_kanji_height"], -1, 2)) if spacing["samples"]["gaps"] else None,
    }, generator.glyphs, allow_partial=payload.get("append_to") is not None)
    return {
        "profile": result,
        "rows": [{k: r.get(k) for k in ("character", "state", "confidence")} for r in rows],
    }
