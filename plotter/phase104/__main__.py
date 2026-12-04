"""Generate the S10.4 printable materials without launching Studio."""

import argparse
import json
from pathlib import Path

from ..data import Reference
from . import make_plan
from .sheets import printable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=300)
    parser.add_argument("--reference", type=Path, default=Path("data/kanjivg.zip"))
    parser.add_argument("--output", type=Path, default=Path("runs/phaseS10.4"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with Reference(args.reference) as reference:
        plan = make_plan(reference, args.budget)
        (args.output / f"training-{args.budget}.pdf").write_bytes(printable(reference, plan["pages"], lambda: None))
    (args.output / f"plan-{args.budget}.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
