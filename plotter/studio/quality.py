"""Flag visible geometry and timing issues. These checks do not certify legibility."""

from itertools import combinations, pairwise

import numpy as np
from scipy.spatial.distance import cdist

from ..designed_hand.kana import PUNCTUATION
from ..geometry import arc_samples


def flag(code, message, glyph, severity="warning"):
    return {
        "code": code,
        "message": message,
        "severity": severity,
        "index": glyph["index"],
        "character": glyph["character"],
    }


def intersections(a, b):
    """Approximate proper crossings using sampled line segments."""
    v, w = np.diff(a, axis=0), np.diff(b, axis=0)
    d = b[:-1][None, :] - a[:-1][:, None]
    denom = v[:, None, 0] * w[None, :, 1] - v[:, None, 1] * w[None, :, 0]
    safe = np.where(np.abs(denom) > 1e-7, denom, np.inf)
    u = (d[..., 0] * w[None, :, 1] - d[..., 1] * w[None, :, 0]) / safe
    t = (d[..., 0] * v[:, None, 1] - d[..., 1] * v[:, None, 0]) / safe
    return int(np.sum((u > 0.015) & (u < 0.985) & (t > 0.015) & (t < 0.985)))


def sample_paths(strokes):
    return [arc_samples(np.asarray(s["cubics"]), 15) for s in strokes]


def quality(document, settings, options, check):
    out = []
    previous = []
    em = settings["size"]
    half = options["width_mm"] / 2
    for glyph in document["glyphs"]:
        check()
        source = glyph["source"]
        if source == "unsupported":
            out.append(
                flag(
                    "unsupported",
                    "対応する字形がありません。この位置のインクは空欄です。",
                    glyph,
                    "error",
                )
            )
        elif "kanjivg" in source.lower():
            out.append(
                flag(
                    "fallback",
                    "KanjiVGの軌跡を全体または一部に使用しています。",
                    glyph,
                    "notice",
                )
            )
        study = glyph.get("source_study", {})
        if study.get("engine") == "phase10.0" and study.get("fallback") == "coverage-or-style":
            out.append(flag("phase100-fallback", "実測候補または学習済み字形がなく、Phase 9.0で補完しました。", glyph, "notice"))
        if study.get("engine") == "phase10.2" and study.get("fallback"):
            reason = {
                "authored-stroke-count": "設計字形の筆画構成を保持しました。",
                "hierarchy-missing": "階層変位の学習資産がなく、設計字形を基準にしました。",
                "no-parts-data": "部品辞書・配置の学習資産を利用できません。",
                "no-personal-profile": "筆跡プロフィールが未選択です。",
                "selective-transfer": "部品を置き換えると接続が変わるため、筆跡変位を保持しました。",
                "topology-guard": "接続・交差の変化を検出し、設計字形に戻しました。",
            }.get(study["fallback"], study["fallback"])
            out.append(flag("phase102-fallback", reason, glyph, "notice"))
        if glyph["alt"] != "hand":
            out.append(
                flag(
                    "alternative",
                    f"手動で代替字形「{glyph['alt']}」を適用しました。",
                    glyph,
                    "notice",
                )
            )
        if source == "edited":
            found = {s["component"] for s in glyph["local"]}
            expected = {p["name"] for p in glyph["expected"] if p["name"]}
            missing = expected - found
            if missing or not glyph["local"]:
                out.append(
                    flag(
                        "missing-part",
                        "編集後に部品または筆画がありません。"
                        + " ".join(sorted(missing)),
                        glyph,
                        "error",
                    )
                )
        if not glyph["strokes"]:
            continue
        left, top, right, bottom = glyph["box_mm"]
        if (
            left < half
            or top < half
            or right + half > settings["width"]
            or bottom + half > settings["height"]
        ):
            out.append(
                flag(
                    "outside-paper",
                    "推定線幅を含めると用紙の外へはみ出します。",
                    glyph,
                    "error",
                )
            )
        elif (
            left < settings["left"] - 0.1
            or top < settings["top"] - 0.1
            or right > settings["width"] - settings["right"] + 0.1
            or bottom > settings["height"] - settings["bottom"] + 0.1
        ):
            out.append(
                flag("outside-margin", "字形が設定した余白に入っています。", glyph)
            )
        if (
            right - left > em * 1.22
            or bottom - top > em * 1.22
            or (
                glyph["character"] not in PUNCTUATION
                and max(right - left, bottom - top) < em * 0.14
            )
        ):
            out.append(
                flag("shape", "字形の縦横寸法が文字サイズに対して極端です。", glyph)
            )
        paths = [p / 10 for p in sample_paths(glyph["strokes"])]
        disconnect = any(
            np.max(np.linalg.norm(c[1:, 0] - c[:-1, -1], axis=1), initial=0) > 0.001
            for c in (np.asarray(s["cubics"]) for s in glyph["strokes"])
        )
        if glyph["source_split"]:
            out.append(
                flag(
                    "reference-gap",
                    "元のパスの間に隙間があり、離筆で分けました。",
                    glyph,
                )
            )
        if disconnect:
            out.append(
                flag(
                    "discontinuous",
                    "連続する曲線の端点が一致しません。",
                    glyph,
                    "error",
                )
            )
        duplicates = False
        for a, b in combinations(paths, 2):
            if (
                min(
                    np.linalg.norm(a[0] - b[0]) + np.linalg.norm(a[-1] - b[-1]),
                    np.linalg.norm(a[0] - b[-1]) + np.linalg.norm(a[-1] - b[0]),
                )
                > 0.58
            ):
                continue
            nearest = cdist(a, b)
            if max(nearest.min(0).mean(), nearest.min(1).mean()) < min(
                half * 0.76, 0.20
            ):
                duplicates = True
                break
        if duplicates:
            out.append(
                flag("duplicate", "位置がほぼ一致する筆画が重複しています。", glyph)
            )
        # A higher threshold for unedited CJK glyphs accommodates deliberate
        # grid and radical crossings. This is a review cue, not a validity test.
        counts = sum(intersections(a, b) for a, b in combinations(paths, 2))
        crossing_limit = len(paths) * (1.8 if source == "edited" else 2.7) + 2
        if counts > crossing_limit:
            out.append(flag("crossing", "筆画数に対して交差が多い字形です。", glyph))
        length_limit = em * (4 if source == "edited" else 5.2)
        if any(
            np.linalg.norm(np.diff(p, axis=0), axis=1).sum() > length_limit
            for p in paths
        ):
            out.append(
                flag(
                    "connection",
                    "通常の字形より長い連続筆画があります。接続を確認してください。",
                    glyph,
                )
            )
        cloud = np.concatenate(paths)
        for a, b, c, d, other in previous:
            if (
                right + half * 2 < a
                or c + half * 2 < left
                or bottom + half * 2 < b
                or d + half * 2 < top
            ):
                continue
            if cdist(cloud, other).min() < half * 1.7:
                out.append(
                    flag(
                        "collision", "隣接文字のインクが重なる可能性があります。", glyph
                    )
                )
                break
        previous.append((left, top, right, bottom, cloud))
    return out


def motion_quality(document, track):
    out = []
    events = track["events"]
    for a, b in pairwise(events):
        a_samples, b_samples = a["samples"], b["samples"]
        xy = np.linalg.norm(np.subtract(a_samples["xy_mm"][-1], b_samples["xy_mm"][0]))
        speed = np.linalg.norm(
            np.subtract(a_samples["velocity_mm_s"][-1], b_samples["velocity_mm_s"][0])
        )
        if xy < 0.001 and speed < 0.001 and a_samples["t_s"][-1] == b_samples["t_s"][0]:
            continue
        owner = (a.get("refs") or b.get("refs") or [[0]])[0][0]
        out.append(
            flag(
                "motion-gap",
                "運筆ブロック境界の時刻・位置または速度が不連続です。",
                document["glyphs"][owner],
                "error",
            )
        )
    return out
