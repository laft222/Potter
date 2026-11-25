"""Prepare blinded comparisons and turn independent preference axes into scores."""

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random

from PIL import Image

from ..data import read_json, write_json
from ..natural_hand.experiment import montage

AXES = ("readability", "naturalness", "consistency", "page")
GENERATOR_OPTIONS = {"dictionary", "motion", "hybrid", "direct", "guarded", "mixed"}


def prepare(out, gallery):
    rng = Random(79411)
    entries = []
    cases = ("letter", "kana", "vertical", "mixed")
    for no, case in enumerate(cases, 1):
        methods = ["prior-rhythm", "hybrid"] if no % 2 else ["dictionary", "hybrid"]
        rng.shuffle(methods)
        pair = f"pair-{no:02d}"
        montage(
            [
                (position, Image.open(gallery / f"{case}-{method}.png"))
                for position, method in zip(("Left", "Right"), methods, strict=True)
            ],
            out / f"{pair}.png",
            side_by_side=True,
        )
        entries.append(
            {"pair": pair, "case": case, "left": methods[0], "right": methods[1]}
        )
    write_json(out / "pairs.json", entries)


def rank(pairs, votes):
    by_id = {p["pair"]: p for p in pairs}
    totals = defaultdict(lambda: [0.0, 0])
    for vote in votes:
        pair = by_id[vote["pair"]]
        axis, chosen = vote["axis"], vote["choice"]
        if axis not in AXES or chosen not in {"left", "right", "tie"}:
            raise ValueError(f"Invalid axis or choice for {vote['pair']}")
        for side in ("left", "right"):
            score = totals[axis, pair[side]]
            score[0] += 0.5 if chosen == "tie" else float(chosen == side)
            score[1] += 1
    # Shrink small comparisons equally so one vote cannot imply certainty.
    rows = [
        {
            "axis": axis,
            "method": method,
            "score": (wins + 1) / (count + 2),
            "votes": count,
        }
        for (axis, method), (wins, count) in totals.items()
    ]
    return sorted(
        rows, key=lambda r: (r["axis"], -r["score"], -r["votes"], r["method"])
    )


def select(scores, axis="naturalness"):
    if axis not in AXES:
        raise ValueError(f"Unknown preference axis {axis}")
    choices = [
        row
        for row in scores
        if row["axis"] == axis
        and row["method"] in GENERATOR_OPTIONS
        and row["votes"] > 0
    ]
    if not choices:
        return "hybrid"
    return max(
        choices, key=lambda r: (r["score"], r["votes"], r["method"] == "hybrid")
    )["method"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser("prepare")
    make.add_argument("--gallery", type=Path, default=Path("runs/observed-hand"))
    make.add_argument("--output", type=Path, required=True)
    scoring = sub.add_parser("rank")
    scoring.add_argument("--pairs", type=Path, required=True)
    scoring.add_argument("--votes", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output, args.gallery)
    else:
        write_json(args.output, rank(read_json(args.pairs), read_json(args.votes)))


if __name__ == "__main__":
    main()
