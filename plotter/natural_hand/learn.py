"""Multi-writer residual statistics and a compact neural stroke regressor."""

from collections import defaultdict

import numpy as np

from ..geometry import arc_samples
from ..phase2.data import read_pack


def features(stroke):
    path = arc_samples(stroke.cubics, 9)
    center = path.mean(0)
    return np.r_[
        (path - center).ravel() / 55,
        center / 109,
        np.linalg.norm(np.diff(path, axis=0), axis=1).sum() / 109,
    ]


def band(stroke):
    delta = arc_samples(stroke.cubics, 3)[-1] - arc_samples(stroke.cubics, 3)[0]
    return int(np.floor((np.arctan2(delta[1], delta[0]) + np.pi) * 4 / np.pi)) % 8


def cov(rows):
    x = np.asarray(rows)
    return np.linalg.cholesky(
        np.cov(x, rowvar=False) * 0.75 + np.eye(x.shape[1]) * 0.16
    )


def train(source, reference):
    import torch
    from torch import nn

    rows = [
        r
        for r in read_pack(source)
        if r["sample"].startswith("jawild/") and r["license"] == "Apache-2.0"
    ]
    by_writer = defaultdict(list)
    by_band = defaultdict(list)
    xs, ys = [], []
    for r in rows:
        glyph = reference.read(r["character"])
        g = np.asarray(r["global"])
        local = np.asarray(r["local"])
        by_writer[r["writer"]].append(g)
        for stroke, y in zip(glyph.strokes, local, strict=True):
            xs.append(features(stroke))
            ys.append(y)
            by_band[band(stroke)].append(y)
    g_cov = cov(
        np.concatenate(
            [np.asarray(x) - np.median(x, axis=0) for x in by_writer.values()]
        )
    )
    strokes = {k: cov(v) for k, v in by_band.items() if len(v) >= 15}
    torch.manual_seed(3602)
    torch.set_num_threads(1)
    x = torch.tensor(np.asarray(xs), dtype=torch.float32)
    y = torch.tensor(np.asarray(ys), dtype=torch.float32)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, 12),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(24):
        for idx in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            loss = nn.functional.smooth_l1_loss(model(x[idx]), y[idx] / 8)
            loss.backward()
            opt.step()
    layers = [
        {
            "weight": layer.weight.detach().numpy().tolist(),
            "bias": layer.bias.detach().numpy().tolist(),
        }
        for layer in model
        if isinstance(layer, nn.Linear)
    ]
    return {
        "writers": sorted(by_writer),
        "glyphs": len(rows),
        "strokes": len(xs),
        "global": g_cov.tolist(),
        "local": {str(k): x.tolist() for k, x in strokes.items()},
        "network": layers,
    }


def neural(stroke, model):
    x = features(stroke)
    for i, layer in enumerate(model["network"]):
        x = np.asarray(layer["weight"]) @ x + layer["bias"]
        if i + 1 < len(model["network"]):
            x = np.tanh(x)
    return x * 8
