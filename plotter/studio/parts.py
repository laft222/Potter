"""Preview a component edit as a bounded change to matching page occurrences."""

import numpy as np

from ..designed_hand.model import bounds
from ..phase70.hand import guards, paths
from .project import glyph_edit


def strokes_of(glyph, part):
    return [row for row in glyph["local"] if row["part"] == part]


def editable(rows):
    return [{key: row[key] for key in ("part", "cubics", "component")} for row in rows]


def identity(glyph, part):
    component = glyph["components"][part]
    return component["name"], component["role"]


def plan_transfer(document, raw, check):
    if not isinstance(raw, dict):
        raise TypeError("部品転用の設定を指定してください。")
    index, part = raw.get("index"), raw.get("part")
    if type(index) is not int or type(part) is not int or part < 0:
        raise ValueError("転用する部品を選んでください。")
    glyphs = document["glyphs"]
    source = next((glyph for glyph in glyphs if glyph["index"] == index), None)
    if not source or source["source"] == "edited" or part >= len(source["components"]):
        raise ValueError("生成した字形上の部品を選んでください。")
    name, role = identity(source, part)
    if not name or not role or not source["components"][part]["authored"]:
        raise ValueError("部品名・役割が特定できる生成部品を選んでください。")
    original = strokes_of(source, part)
    edit = glyph_edit(raw.get("edit"))
    revised = [row for row in edit.get("strokes", ()) if row["part"] == part]
    base = tuple(np.asarray(row["cubics"]) for row in original)
    if (
        not base
        or len(base) != len(revised)
        or any(
            a.shape != np.asarray(b["cubics"]).shape or b["component"] != name
            for a, b in zip(base, revised, strict=True)
        )
    ):
        raise ValueError("転用では筆順と筆画構成を維持してください。")
    delta = tuple(
        np.asarray(row["cubics"]) - a for a, row in zip(base, revised, strict=True)
    )
    maximum = max(float(np.linalg.norm(d, axis=-1).max()) for d in delta)
    if maximum < 1e-5 or maximum > 9:
        raise ValueError("9座標単位以内で部品の軌跡を調整してから転用してください。")

    source_box = bounds(base)
    candidates = []
    for target in glyphs:
        check()
        if (
            target["character"] == source["character"]
            or target["source"] == "edited"
            or target["alt"] != "hand"
        ):
            continue
        matches = [
            i
            for i, component in enumerate(target["components"])
            if component["authored"] and identity(target, i) == (name, role)
        ]
        if len(matches) != 1:
            continue
        group = matches[0]
        rows = strokes_of(target, group)
        own = tuple(np.asarray(row["cubics"]) for row in rows)
        if len(own) != len(delta) or any(
            a.shape != d.shape for a, d in zip(own, delta, strict=True)
        ):
            continue
        own_box = bounds(own)
        scale = np.clip(
            (own_box[2:] - own_box[:2])
            / np.maximum(source_box[2:] - source_box[:2], 1),
            0.6,
            1.5,
        )
        proposed = tuple(a + d * scale for a, d in zip(own, delta, strict=True))
        neighbors = [
            paths((np.asarray(row["cubics"]),))[0]
            for row in target["local"]
            if row["part"] != group
        ]
        if guards(own, proposed, neighbors):
            continue
        old = editable(target["local"])
        after = iter(proposed)
        updated = [
            {**row, "cubics": next(after).round(5).tolist()}
            if row["part"] == group
            else row
            for row in old
        ]
        checked = glyph_edit({"alt": "hand", "strokes": updated})
        candidates.append(
            {
                "index": target["index"],
                "character": target["character"],
                "part": group,
                "before": old,
                "edit": checked,
            }
        )
        if len(candidates) == 24:
            break
    return {"component": name, "role": role, "candidates": candidates}
