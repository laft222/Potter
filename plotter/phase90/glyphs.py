"""Interchangeable vector teachers with explicit provenance and fallbacks."""

import json
from functools import lru_cache
from importlib.resources import files

import numpy as np
from scipy.spatial.distance import cdist

from ..data import stroke_cubics
from ..designed_hand.page import record
from ..geometry import arc_samples
from ..phase70.hand import guards, paths
from ..phase80.plan import build
from ..phase81.shape import plan_slot

SOURCES = {
    "integrated": "構造と学習した部品余白",
    "reference": "KanjiVG基準",
    "klee": "Klee Oneからの推定",
    "paper": "日本語原稿からの推定",
    "online": "オンライン筆記座標",
    "shared": "複数出典から学習した部品余白",
}
SYMBOL_PATHS = {
    "(": ("M61 18 C43 30 36 45 38 60 C39 70 47 79 60 84",),
    ")": ("M39 18 C57 29 64 46 62 61 C60 71 51 79 39 84",),
    "[": ("M59 20 L40 20 L39 82 L60 81",),
    "]": ("M40 20 L60 20 L61 82 L41 81",),
    "+": ("M25 51 Q50 49 76 51", "M51 25 Q50 50 50 76"),
    "-": ("M25 52 Q48 49 75 51",),
    "%": (
        "M38 23 C25 20 21 38 30 42 C39 46 45 32 38 23",
        "M72 24 Q52 51 29 77",
        "M68 57 C57 56 56 72 63 76 C73 78 77 61 68 57",
    ),
}
SYMBOL_ALIASES = dict(zip("（）［］＋－％", "()[]+-%", strict=True))


@lru_cache(maxsize=14)
def symbol_curves(char):
    return tuple(
        stroke_cubics(path) for path in SYMBOL_PATHS[SYMBOL_ALIASES.get(char, char)]
    )


def replace_missing_symbol(slot):
    char = slot["character"]
    if slot["source"] != "unsupported" or slot["alt"] != "hand":
        return slot
    if SYMBOL_ALIASES.get(char, char) not in SYMBOL_PATHS:
        return slot
    parts = [{"name": char, "role": "", "authored": True}]
    rows = [
        {**record(curve, 0, i, char), "part": 0}
        for i, curve in enumerate(symbol_curves(char), 1)
    ]
    return {
        **slot,
        "source": "authored phase9 symbol",
        "strokes": rows,
        "components": parts,
        "expected": parts,
    }


@lru_cache(maxsize=1)
def teachers():
    return json.loads(files(__package__).joinpath("teachers.json").read_text())


def curve_set(slot):
    return tuple(np.asarray(row["cubics"], dtype=float) for row in slot["strokes"])


def paired_bounds(old, new):
    before, after = paths(old), paths(new)
    distances = cdist(before.reshape(-1, 2), after.reshape(-1, 2))
    return float((distances.min(0).mean() + distances.min(1).mean()) / 2)


def role_key(part):
    return part["role"] or "standalone"


def role_partitions(slot):
    groups = {}
    for i, stroke in enumerate(slot["strokes"]):
        groups.setdefault(stroke["part"], []).append(i)
    for part, indices in sorted(groups.items()):
        if part < len(slot["components"]):
            yield slot["components"][part], indices


def shared_space(slot, strength):
    original = curve_set(slot)
    if not original or len(slot["components"]) < 2:
        return slot, [], "single-component"
    model = teachers()["roles"]
    curves = list(original)
    changes = []
    for part, indices in role_partitions(slot):
        key = role_key(part)
        profile = model.get(part["name"] + "/" + key) or model.get(key)
        if profile is None:
            continue
        current = [curves[i] for i in indices]
        cloud = paths(current).reshape(-1, 2)
        center = cloud.mean(0)
        shift = np.clip(np.asarray(profile["shift"]), -2.3, 2.3) * strength
        scale = np.exp(np.clip(profile["log_scale"], -0.075, 0.075) * strength)
        proposed = [(p - center) * scale + center + shift for p in current]
        neighbor = [p for i, p in enumerate(curves) if i not in indices]
        reject = guards(current, proposed, paths(neighbor))
        if not reject:
            for i, revised in zip(indices, proposed, strict=True):
                curves[i] = revised
        changes.append(
            {
                "component": part["name"],
                "role": key,
                "accepted": not reject,
                "reason": reject,
                "training_glyphs": profile["characters"],
            }
        )
    if not any(c["accepted"] for c in changes):
        return slot, changes, "no-valid-role"
    revised = [
        {**row, "cubics": p.round(5).tolist()}
        for row, p in zip(slot["strokes"], curves, strict=True)
    ]
    return (
        {**slot, "strokes": revised},
        changes,
        "",
    )


def teacher_slot(slot, entry, source):
    original = curve_set(slot)
    new = tuple(np.asarray(p, dtype=float) for p in entry["curves"])
    if len(new) != len(original):
        return slot, "count-mismatch"
    cloud = paths(new).reshape(-1, 2)
    if (cloud < 0).any() or (cloud > 100).any():
        return slot, "outside-cell"
    if source == "online" and paired_bounds(original, new) > 12.0:
        return slot, "shape-distance"
    if reject := guards(original, new, ()):
        return slot, reject
    strokes = [
        {**row, "cubics": p.round(5).tolist()}
        for row, p in zip(slot["strokes"], new, strict=True)
    ]
    return {**slot, "source": entry["source"], "strokes": strokes}, ""


def changed_contacts(original, proposed):
    # Recheck the entire glyph after geometry and movement planning. A sequence
    # of safe component edits can still change the final relationship.
    def distances(slot):
        count = len(slot["strokes"])
        sampled = np.concatenate([arc_samples(c, 19) for c in curve_set(slot)])
        return cdist(sampled, sampled).reshape(count, 19, count, 19).min(axis=(1, 3))

    before, after = distances(original), distances(proposed)
    lost = (before <= 1.7) & (after > 4.0)
    added = (before >= 5.0) & (after < 1.25)
    return bool(np.tril(lost | added, -1).any())


def select(engine, slot, settings, phrase):
    slot = replace_missing_symbol(slot)
    method = settings["glyph_source"]
    base = slot["source"]
    info = {"requested": method, "base": base}
    explicit = slot["alt"] != "hand" or base == "edited"
    char = slot["character"]
    source_changed = False
    original = slot
    if explicit or not slot["strokes"]:
        info["fallback"] = "explicit-alternative" if explicit else "unsupported"
    elif method == "reference":
        if engine.reference.has(char):
            glyph, rows = engine.shape(
                char, slot["style"], settings["simplification"], "reference"
            )
            from ..studio.layout import separated

            rows, split = separated(rows)
            slot = {
                **slot,
                "strokes": rows,
                "source_split": split,
                "source": glyph.source,
                "components": [
                    {"name": p.name, "role": p.role, "authored": p.authored}
                    for p in glyph.parts
                ],
            }
            info.update(order="reference", sample=f"KanjiVG:{ord(char):05x}")
            source_changed = True
        else:
            info["fallback"] = "missing-reference"
    elif method in {"klee", "paper", "online"}:
        entry = teachers()["sources"][method].get(char)
        if entry is None:
            info["fallback"] = "no-teacher-for-character"
        else:
            slot, reject = teacher_slot(slot, entry, method)
            if reject:
                info["fallback"] = reject
            else:
                info.update(order=entry["order"], sample=entry["id"])
                source_changed = True
    else:
        slot, decisions, reason = shared_space(
            slot, 0.70 if method == "integrated" else 1.0
        )
        info["component_space"] = decisions
        if reason:
            info["fallback"] = reason
        # The integrated model keeps baseline glyph identity and transfers only
        # role-space learned across sources. It never mixes full-glyph sources.
    tags = engine.stroke_tags(char)
    item = plan_slot(
        build(slot, tags, settings, geometry=not source_changed), settings, phrase
    )
    decisions = info.get("component_space", ())
    if any(d["accepted"] for d in decisions):
        baseline = plan_slot(build(original, tags, settings), settings, phrase)
        if changed_contacts(baseline, item):
            for d in decisions:
                if d["accepted"]:
                    d.update(accepted=False, reason="final-contact-recheck")
            item = baseline
            info["fallback"] = "final-contact-recheck"
    return {**item, "source_study": info}
