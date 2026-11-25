"""Conservative reranking and joint boundary/character dynamic programming."""

from math import log

from ..phase31.ocr_audit import align


def candidates(base, line, edge, language, weight):
    crop = edge["crop_scores"]
    items = []
    for char in sorted(set(line) | set(crop) | {base}):
        lp = line.get(char, 0.0)
        cp = crop.get(char, 0.0)
        # The LM may favor an image candidate, never invent a character.
        allowed = char == base or (
            bool(line)
            and (
                (lp >= 0.025 and cp >= 0.018)
                or (lp >= 0.14 and cp >= 0.007)
                or (lp >= 0.06 and cp >= 0.07)
            )
            and line.get(base, 0.0) < 0.90
        )
        image = 0.64 * log(lp + 0.012) + 0.36 * log(cp + 0.018)
        relative = language.get(char, language.get(base, 0.0)) - language.get(base, 0.0)
        relative = max(-4.0, min(4.0, relative))
        items.append(
            {
                "char": char,
                "line": lp,
                "crop": cp,
                "image": image,
                "context": relative,
                "score": image + weight * relative,
                "eligible": allowed,
            }
        )
    return sorted(items, key=lambda c: (-c["score"], c["char"]))


def slot(candidates_, edge, base, allow_changes):
    original = next(x for x in candidates_ if x["char"] == base)
    allowed = [
        c for c in candidates_ if c["eligible"] and (allow_changes or c["char"] == base)
    ]
    best = allowed[0]
    gap = best["score"] - original["score"]
    chosen = best if best["char"] == base or gap >= 0.22 else original
    rank = 0.76 * chosen["line"] + 0.19 * chosen["crop"] + 0.05 * edge["single_score"]
    quality = rank * max(0.3, 1 - 0.6 * edge["cut"])
    return {
        "char": chosen["char"],
        "box": edge["box"],
        "base": base,
        "quality": quality,
        "cut": edge["cut"],
        "baseline": edge["baseline"],
        "alternatives": candidates_,
        "change_margin": gap if chosen["char"] != base else None,
    }


def decode(line, language, *, use_context=False, use_geometry=False, weight=0.0):
    text = line["text"]
    if not line["lattice"]:
        return [
            {
                "char": c,
                "base": c,
                "box": None,
                "quality": 0.0,
                "cut": None,
                "baseline": True,
                "alternatives": [],
            }
            for c in text
        ]
    dp = {}
    for i, edges in enumerate(line["lattice"]):
        base = text[i]
        proposed = {}
        for edge in edges:
            if (not use_geometry and not edge["baseline"]) or (
                i and edge["a"] not in dp
            ):
                continue
            group = candidates(
                base,
                line["ranks"][i],
                edge,
                language[i] if use_context else {},
                weight if use_context else 0.0,
            )
            cell = slot(group, edge, base, use_context)
            picked = next(x for x in group if x["char"] == cell["char"])
            value = (
                picked["score"]
                - 1.32 * edge["geometry"]
                - (0.075 if not edge["baseline"] else 0.0)
            )
            # With no line-token alignment, recognition remains unchanged and geometry remains image-based.
            if not line["ranks"][i]:
                value = -1.32 * edge["geometry"] - (
                    0.075 if not edge["baseline"] else 0.0
                )
            prior, previous = dp[edge["a"]] if i else (0.0, [])
            if edge["b"] not in proposed or prior + value > proposed[edge["b"]][0]:
                proposed[edge["b"]] = (prior + value, [*previous, cell])
        if not proposed:
            return [
                {
                    "char": c,
                    "base": c,
                    "box": r["box"],
                    "quality": 0.0,
                    "cut": None,
                    "baseline": True,
                    "alternatives": [],
                }
                for c, r in zip(text, line["legacy"], strict=True)
            ]
        dp = proposed
    return max(dp.values(), key=lambda x: x[0])[1]


def align_known(text, tokens):
    """Forced alignment with explicit skip and mismatch states, using image evidence."""
    n, m = len(text), len(tokens)
    costs = {(0, 0): (0.0, [])}
    for i in range(n + 1):
        for j in range(m + 1):
            if i == j == 0:
                continue
            trial = []
            if i and j:
                token = tokens[j - 1]
                expected = text[i - 1]
                evidence = next(
                    (a for a in token["alternatives"] if a["char"] == expected), None
                )
                if expected == token["char"]:
                    move, cost = "aligned", 0.14
                elif evidence and (
                    evidence["line"] >= 0.035 or evidence["crop"] >= 0.045
                ):
                    move, cost = "image_candidate", 0.75
                else:
                    move, cost = "conflict", 1.90
                trial.append(
                    (
                        i - 1,
                        j - 1,
                        cost,
                        {
                            "status": move,
                            "i": i - 1,
                            "j": j - 1,
                            "expected": expected,
                            "observed": token["char"],
                        },
                    )
                )
            if i:
                trial.append(
                    (
                        i - 1,
                        j,
                        1.06,
                        {
                            "status": "missing_region",
                            "i": i - 1,
                            "j": None,
                            "expected": text[i - 1],
                            "observed": None,
                        },
                    )
                )
            if j:
                trial.append(
                    (
                        i,
                        j - 1,
                        1.02,
                        {
                            "status": "extra_region",
                            "i": None,
                            "j": j - 1,
                            "expected": None,
                            "observed": tokens[j - 1]["char"],
                        },
                    )
                )
            a, b, extra, op = min(trial, key=lambda r: costs[r[0], r[1]][0] + r[2])
            cost, path = costs[a, b]
            costs[i, j] = cost + extra, [*path, op]
    return costs[n, m][1]


def errors(expected, tokens):
    return sum(
        kind != "match"
        for _, _, kind in align(expected, "".join(r["char"] for r in tokens))
    )
