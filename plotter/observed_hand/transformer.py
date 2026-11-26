"""Generate whole strokes and their pen lifts from text and style embeddings."""

from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from ..data import atomic_bytes, write_json
from .corpus import normalize, resample

POINTS = 11
SLOTS = 25


class StrokeTransformer(nn.Module):
    def __init__(self, labels, writers):
        super().__init__()
        self.labels = list(labels)
        self.writers = list(writers)
        self.char_id = {c: i for i, c in enumerate(labels)}
        self.style_id = {s: i for i, s in enumerate(writers)}
        self.character = nn.Embedding(len(labels), 64)
        self.style = nn.Embedding(len(writers), 64)
        self.rank = nn.Embedding(SLOTS, 64)
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                64, 4, 128, dropout=0.08, batch_first=True, norm_first=True
            ),
            num_layers=3,
            norm=nn.LayerNorm(64),
            enable_nested_tensor=False,
        )
        self.trace = nn.Linear(64, POINTS * 2)
        self.stop = nn.Linear(64, 1)

    def forward(self, label, style):
        query = self.character(label) + self.style(style) * 0.40
        sequence = query[:, None] + self.rank.weight[None]
        state = self.layers(sequence)
        return self.trace(state).reshape(-1, SLOTS, POINTS, 2), self.stop(
            state
        ).squeeze(-1)

    @torch.inference_mode()
    def predict(self, char, writer):
        if char not in self.char_id:
            return None
        style = (
            writer if writer in self.style_id and not ("ぁ" <= char <= "ゖ") else None
        )
        if style not in self.style_id:
            return None
        paths, scores = self(
            torch.tensor([self.char_id[char]]), torch.tensor([self.style_id[style]])
        )
        end = int(scores[0].argmax()) + 1
        coords = paths[0, :end].numpy()
        if not np.isfinite(coords).all() or np.ptp(coords, axis=(0, 1)).max() < 0.20:
            return None
        return normalize(coords)


def batch(model, records):
    labels, styles, end = [], [], []
    coords = np.zeros((len(records), SLOTS, POINTS, 2), dtype=np.float32)
    for i, item in enumerate(records):
        labels.append(model.char_id[item.character])
        styles.append(model.style_id[item.writer])
        paths = normalize(item.paths)
        end.append(len(paths) - 1)
        coords[i, : len(paths)] = [resample(q, POINTS) for q in paths]
    return (
        torch.tensor(labels),
        torch.tensor(styles),
        torch.from_numpy(coords),
        torch.tensor(end),
    )


def objective(model, labels, styles, target, end):
    coords, stop = model(labels, styles)
    mask = torch.arange(SLOTS)[None] <= end[:, None]
    spatial = nn.functional.smooth_l1_loss(coords[mask], target[mask], beta=0.055)
    ends = nn.functional.smooth_l1_loss(
        coords[mask][:, [0, -1]], target[mask][:, [0, -1]], beta=0.055
    )
    classification = nn.functional.cross_entropy(stop, end)
    return spatial + 0.25 * ends + 0.08 * classification


def fit(records, path, epochs=75):
    torch.set_num_threads(2)
    torch.manual_seed(4261)
    pool = [
        s
        for s in records
        if s.source in {"Tegaki", "StrokeLOD"} and 0 < len(s.paths) <= SLOTS
    ]
    train = [s for s in pool if s.split == "train"]
    labels = sorted({s.character for s in train})
    writers = sorted({s.writer for s in train}, key=lambda w: w or "")
    valid = [s for s in pool if s.split == "validation" and s.character in labels]
    net = StrokeTransformer(labels, writers)
    train_batch, valid_batch = batch(net, train), batch(net, valid)
    optim = torch.optim.AdamW(net.parameters(), lr=0.0025)
    best = float("inf")
    start = perf_counter()
    summary = None
    for epoch in range(epochs):
        net.train()
        for ids in torch.randperm(len(train)).split(48):
            optim.zero_grad()
            cost = objective(net, *(x[ids] for x in train_batch))
            cost.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
        net.eval()
        with torch.no_grad():
            val = float(objective(net, *valid_batch))
        if val < best:
            best = val
            with BytesIO() as checkpoint:
                torch.save(
                    {"labels": labels, "writers": writers, "weights": net.state_dict()},
                    checkpoint,
                )
                atomic_bytes(path, checkpoint.getvalue())
            summary = {
                "epoch": epoch + 1,
                "validation_loss": val,
                "training_recordings": len(train),
                "validation_recordings": len(valid),
                "characters": len(labels),
                "style_groups": len(writers),
            }
        if epoch % 15 == 0 or epoch + 1 == epochs:
            print(
                "stroke-transformer",
                epoch + 1,
                round(val, 5),
                round(perf_counter() - start, 1),
                flush=True,
            )
    write_json(
        Path(path).with_suffix(".json"),
        summary | {"training_seconds": perf_counter() - start},
    )
    return load(path)


def load(path):
    torch.set_num_threads(2)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = StrokeTransformer(ckpt["labels"], ckpt["writers"])
    net.load_state_dict(ckpt["weights"])
    return net.eval()
