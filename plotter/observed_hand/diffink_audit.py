"""Test the released CPU InkVAE checkpoint and the DiffInk text vocabulary."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from ..data import digest, read_json, write_json
from ..stroke_evaluate import export_csv
from .corpus import read_tegaki
from .expanded import lod_expansion
from .online_study import EXAMPLES

VAE_SHA = "eb3001b7d5140a303f9f42783a77e786735b5629644dbbba7821067bf8d64fc7"
VOCAB_SHA = "8e618fed59ea03fca214d45b988897be4e5bb2177896d26e9f164c39bbb9d4d3"


def verify_vocab(file, out):
    if digest(file) != VOCAB_SHA:
        raise ValueError("Unexpected DiffInk vocabulary hash")
    vocab = read_json(file)
    cases = []
    for name, (script, direction) in EXAMPLES.items():
        text = [c for c in script if not c.isspace()]
        missing = [c for c in text if c not in vocab]
        cases.append(
            {
                "case": name,
                "direction": direction,
                "glyphs": len(text),
                "supported": len(text) - len(missing),
                "missing": "".join(sorted(set(missing))),
            }
        )
    export_csv(out / "diffink-vocabulary.csv", cases)
    return {
        "tokens": len(vocab),
        "hiragana": "".join(
            sorted(x for x in vocab if len(x) == 1 and "ぁ" <= x <= "ゖ")
        ),
        "katakana": "".join(
            sorted(x for x in vocab if len(x) == 1 and "ァ" <= x <= "ヺ")
        ),
        "fully_supported_examples": sum(r["supported"] == r["glyphs"] for r in cases),
        "checkpoint_sha256": VAE_SHA,
        "vocabulary_sha256": VOCAB_SHA,
    }


def vae_audit(source, weights, rows):
    import torch

    from .direct import encode

    if digest(weights) != VAE_SHA:
        raise ValueError("Unexpected released InkVAE hash")
    torch.set_num_threads(2)
    sys.path.insert(0, str(source.resolve()))
    try:
        from model.gmm import get_mixture_coef
        from model.vae import VAE
        from utils.utils import ModelConfig, load_config_from_yaml
    finally:
        sys.path.pop(0)
    before = perf_counter()
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in saved["model_state_dict"].items()}
    config = load_config_from_yaml(source / "configs/vae_config.yaml")
    config["num_text_embedding"] = int(state["ocr_model.output_fc.weight"].shape[0])
    config["num_writer"] = int(state["style_classifier.mlp.8.weight"].shape[0])
    model = VAE(ModelConfig(config)).eval()
    model.load_state_dict(state, strict=True)
    initialized = perf_counter() - before
    results = []
    with torch.inference_mode():
        for sample in rows:
            xy, events = encode(sample.paths)
            events[-1] = 1  # DiffInk uses a separate zero-displacement end token.
            delta = np.diff(xy, axis=0, prepend=np.zeros((1, 2)))
            data = np.concatenate([delta, np.eye(3)[events]], axis=1)
            padding = np.repeat([[0, 0, 0, 0, 1]], 1 + (-(len(data) + 1) % 8), axis=0)
            packed = torch.tensor(
                np.concatenate([data, padding]).T[None], dtype=torch.float32
            )
            start = perf_counter()
            _, mean, _ = model.encode(packed)
            scores = model.decode(mean)
            pi, x, y, _, _, _, pen, _ = get_mixture_coef(scores, 20)
            index = pi.argmax(dim=1, keepdim=True)
            offsets = torch.cat((x.gather(1, index), y.gather(1, index)), dim=1)[
                0
            ].T.numpy()
            events_predicted = pen.argmax(dim=1).numpy()[0, : len(events)]
            seconds = perf_counter() - start
            end = np.flatnonzero(events_predicted == 2)
            n = int(end[0]) if len(end) else len(events)
            points = np.cumsum(offsets[: len(xy)], axis=0)
            alignment_error = float(
                np.linalg.norm((points - points[0]) - (xy - xy[0]), axis=1).mean()
            )
            results.append(
                {
                    "character": sample.character,
                    "source": sample.source,
                    "reference_strokes": len(sample.paths),
                    "decoded_strokes": int(
                        np.sum(events_predicted[: max(0, n - 1)] == 1)
                    )
                    + int(n > 0),
                    "eos_in_input_length": int(len(end) > 0),
                    "state_accuracy": float(np.mean(events_predicted == events)),
                    "mean_spatial_error_in_cell": alignment_error,
                    "seconds": seconds,
                }
            )
    return results, initialized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    out = root / "runs/online-composition"
    results = verify_vocab(args.vocabulary, out)
    tegaki = read_tegaki(root / "runs/observed-hand/sources/tegaki.tar.gz")
    lod = lod_expansion(
        root / "docs/observed-hand-results/strokelod-xy.json",
        root / "docs/online-composition-results/strokelod-additions.json",
    )
    held = [
        r
        for r in tegaki
        if r.split == "test"
        and r.writer == "japanese-native1"
        and r.character in "一三水金安近"
    ]
    kana = [
        next(s for s in lod if s.character == c and s.split == "test") for c in "あのを"
    ]
    scores, elapsed = vae_audit(args.source, args.weights, [*held, *kana])
    export_csv(out / "diffink-vae.csv", scores)
    write_json(
        out / "diffink-audit.json",
        results
        | {
            "processed_held_glyphs": len(scores),
            "cpu_initialization_seconds": elapsed,
            "test_kind": "autoencoder reconstruction from supplied XY and pen events",
        },
    )


if __name__ == "__main__":
    main()
