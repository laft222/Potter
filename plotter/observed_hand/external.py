"""Exercise the Japanese SDT checkpoint and a lognormal pen-time baseline on CPU."""

import argparse
import sys
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import log_ndtr, ndtr

from ..data import Reference, write_json
from ..natural_hand.experiment import montage
from ..natural_hand.render import raster
from ..phase23.cli import fetch_sdt
from ..phase23.geometry import decode, polyline
from ..phase23.sdt import COMMIT, SDT, condition_image
from ..rhythm.experiment import union
from ..stroke_evaluate import export_csv
from .corpus import WRITERS, acquire, load, normalize
from .engine import WIDTH, Engine, smooth_curve

TEXT = "駅の近くへ水練習漢機"


def progress(time, sigma=0.46, mu=-0.65):
    """Truncated lognormal CDF of a single pulse on the unit time interval."""
    t = np.asarray(time)
    positive = t > 0
    z = (np.log(np.maximum(t, 1e-12)) - mu) / sigma
    return np.where(
        positive, np.minimum(ndtr(z) / np.exp(log_ndtr(-mu / sigma)), 1.0), 0.0
    )


def timings(out):
    t = np.linspace(0, 1, 301)
    curve = progress(t)
    velocity = np.diff(curve) / np.diff(t)
    write_json(
        out / "lognormal.json",
        {
            "model": "single lognormal velocity pulse / normalized time",
            "observed_timestamps": False,
            "peak_at": float(t[np.argmax(velocity)]),
            "peak_vs_uniform": float(velocity.max()),
            "progress_at_half_time": float(progress(0.50)),
            "final_progress": float(curve[-1]),
        },
    )


def diffink_shapes(root, out, source):
    """Check the upstream InkVAE tensor contract without restricted checkpoint weights."""
    import torch

    from .direct import encode

    sys.path.insert(0, str(source.resolve()))
    try:
        from model.vae import VAE
        from utils.utils import ModelConfig, load_config_from_yaml
    finally:
        sys.path.pop(0)
    acquire(out / "sources")
    records = load(
        out / "sources", root / "docs/observed-hand-results/strokelod-xy.json"
    )
    item = next(s for s in records if s.character == "漢" and s.split == "train")
    xy, events = encode(item.paths)
    states = np.eye(3)[events]
    display_deltas = np.diff(xy, axis=0, prepend=np.zeros((1, 2)))
    traced = np.concatenate([display_deltas, states], axis=1)
    padded = np.pad(traced, ((0, -len(traced) % 8), (0, 0)))
    inputs = torch.tensor(padded.T[None], dtype=torch.float32)
    torch.set_num_threads(2)
    torch.manual_seed(613)
    config = ModelConfig(load_config_from_yaml(source / "configs/vae_config.yaml"))
    model = VAE(config).eval()
    with torch.inference_mode():
        latent, _, _ = model.encode(inputs)
        result = model.decode(latent)
    write_json(
        out / "diffink-smoke.json",
        {
            "checkpoint_used": False,
            "character": item.character,
            "input_shape": list(inputs.shape),
            "latent_shape": list(latent.shape),
            "decoder_shape": list(result.shape),
            "finite_logits": bool(torch.isfinite(result).all()),
            "device": "cpu",
        },
    )


def sdt_run(root, out):
    cache = out / "sdt"
    fetch_sdt(cache)
    source = out / "sources"
    acquire(source)
    records = load(source, root / "docs/observed-hand-results/strokelod-xy.json")
    sdt = SDT(cache / f"SDT-{COMMIT}", cache / "japanese.pth")
    rows = []
    profiles = {}
    with Reference(root / "data/kanjivg.zip") as ref:
        engine = Engine(records, ref)
        for method, writer in WRITERS.items():
            train = [
                s
                for s in records
                if s.split == "train"
                and s.writer == writer
                and f"{writer}/s1/" in s.sample_id
            ]
            support = [
                condition_image([polyline(p) for p in s.paths]) for s in train[:14]
            ]
            before = perf_counter()
            tokens = sdt.generate(support, list(TEXT), max_len=150)
            seconds = perf_counter() - before
            doc = engine.document(TEXT, style=method)
            generated = deepcopy(doc)
            orig = {
                s.character: len(s.paths)
                for s in records
                if s.writer == writer and s.split == "test"
            }
            for char, token, glyph in zip(
                TEXT, tokens, generated["glyphs"], strict=True
            ):
                canonical = [s.cubics for s in ref.read(char).strokes]
                paths, info = decode(token, canonical)
                source_xy = info.pop("mapped_polylines", [])
                rows.append(
                    {
                        "style": method,
                        "character": char,
                        "generated_strokes": len(paths),
                        "held_capture_strokes": orig.get(char),
                        **info,
                    }
                )
                if not source_xy:
                    glyph["strokes"] = []
                    continue
                old = np.concatenate(
                    [np.asarray(s["cubics"]).reshape(-1, 2) for s in glyph["strokes"]]
                )
                center = (old.max(0) + old.min(0)) / 2
                glyph["strokes"] = [
                    {
                        "order": i + 1,
                        "id": f"sdt-{i + 1}",
                        "cubics": (smooth_curve(p * 80) + center).tolist(),
                        "width": [WIDTH] * 4,
                    }
                    for i, p in enumerate(normalize([np.asarray(q) for q in source_xy]))
                ]
            profiles[method] = {
                "cpu_seconds_10_characters": seconds,
                "support_glyphs": len(support),
            }
            if method == "native":
                frame = union([doc, generated])
                montage(
                    [
                        ("Measured dictionary", raster(doc, 0.70, frame=frame)),
                        (
                            "Japanese SDT / independent pen predictions",
                            raster(generated, 0.70, frame=frame),
                        ),
                    ],
                    out / "sdt-comparison.png",
                )
    write_json(
        out / "sdt-runtime.json",
        {"cpu_load_seconds": sdt.load_seconds, "styles": profiles},
    )
    export_csv(out / "sdt.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdt", action="store_true")
    parser.add_argument("--diffink-source", type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    out = root / "runs/observed-hand"
    timings(out)
    if args.diffink_source:
        diffink_shapes(root, out, args.diffink_source)
    if args.sdt:
        sdt_run(root, out)


if __name__ == "__main__":
    main()
