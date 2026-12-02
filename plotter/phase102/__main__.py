"""Rebuild a compact Phase 2 hierarchy from its preserved training targets."""

import argparse
from pathlib import Path

from ..data import Reference, digest, read_json
from ..phase2.data import read_pack, write_pack
from ..phase2.model import train
from ..phase2.structure import FeatureStore


def restore(reference, teacher, split, output):
    targets = read_pack(teacher)
    partition = read_json(split)
    with Reference(reference) as ref:
        if (
            targets["split"] != "train"
            or targets["reference"] != ref.source
            or partition["source"] != ref.source
            or set(targets["rows"]) - set(partition["train"])
        ):
            raise ValueError("Phase 2の学習分割または基準字形が一致しません。")
        samples = [(c, r) for c, r in targets["rows"].items() if r["confidence"] >= 0.46]
        features = FeatureStore({c: ref.read(c) for c, _ in samples})
        saved = train(samples, features, 22026, methods=("hierarchical",))
        write_pack(output, {
            **saved, "kind": "phase102-hierarchy", "source": ref.source,
            "teacher": targets["source"], "teacher_sha256": digest(teacher),
            "partition_sha256": digest(split), "sample_count": len(samples),
        })
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/kanjivg.zip"))
    parser.add_argument("--teacher", type=Path, default=Path("runs/phase2/teachers/klee/train.json.gz"))
    parser.add_argument("--split", type=Path, default=Path("runs/phase2/split.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/phase10.2/hierarchy.json.gz"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = restore(args.reference, args.teacher, args.split, args.output)
    print(f"{len(result['train_characters'])} training characters → {args.output}")


if __name__ == "__main__":
    main()
