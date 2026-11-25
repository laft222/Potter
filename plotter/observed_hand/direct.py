"""A small text- and writer-conditioned autoregressive pen-event baseline."""

from io import BytesIO
from time import perf_counter

import numpy as np
import torch
from torch import nn

from ..data import atomic_bytes
from .corpus import normalize, resample

STROKE_POINTS = 11
MAX_POINTS = 40 * STROKE_POINTS


def encode(paths):
    coords, events = [], []
    for i, p in enumerate(normalize(paths)):
        xy = resample(p, STROKE_POINTS)
        coords.extend(xy)
        events.extend([0] * (len(xy) - 1) + [2 if i == len(paths) - 1 else 1])
    return np.array(coords, dtype=np.float32), np.array(events)


def batch(records, characters, writers):
    examples = [encode(s.paths) for s in records]
    size = max(len(e) for _, e in examples)
    xy = torch.zeros((len(records), size, 2))
    events = torch.full((len(records), size), -100, dtype=torch.long)
    for i, (x, e) in enumerate(examples):
        xy[i, : len(x)] = torch.from_numpy(x)
        events[i, : len(e)] = torch.from_numpy(e)
    labels = torch.tensor([characters.index(r.character) for r in records])
    styles = torch.tensor([writers.index(r.writer) for r in records])
    return xy, events, labels, styles


class Direct(nn.Module):
    def __init__(self, characters, writers):
        super().__init__()
        self.characters = list(characters)
        self.writers = list(writers)
        self.content = nn.Embedding(len(characters), 48)
        self.style = nn.Embedding(len(writers), 12)
        self.input = nn.Linear(5 + 4 + 48 + 12, 112)
        self.core = nn.GRU(112, 112, num_layers=2, batch_first=True)
        self.output = nn.Linear(112, 5)

    def condition(self, chars, writers):
        return torch.cat((self.content(chars), self.style(writers)), dim=-1)

    def forward(self, previous, condition, steps, hidden=None):
        clock = torch.stack(
            (
                torch.sin(steps * 0.23),
                torch.cos(steps * 0.23),
                steps / MAX_POINTS,
                (steps % STROKE_POINTS) / STROKE_POINTS,
            ),
            dim=-1,
        )
        u = torch.cat(
            (
                previous,
                clock[None].expand(len(previous), -1, -1),
                condition[:, None].expand(-1, len(steps), -1),
            ),
            dim=-1,
        )
        h, memory = self.core(torch.tanh(self.input(u)), hidden)
        result = self.output(h)
        return result[..., :2], result[..., 2:], memory

    @torch.inference_mode()
    def predict(self, char, writer):
        return self.predict_many([(char, writer)])[0]

    @torch.inference_mode()
    def predict_many(self, labels):
        outputs = [(None, None)] * len(labels)
        valid = [
            (i, char, writer)
            for i, (char, writer) in enumerate(labels)
            if char in self.characters and writer in self.writers
        ]
        if not valid:
            return outputs
        condition = self.condition(
            torch.tensor([self.characters.index(c) for _, c, _ in valid]),
            torch.tensor([self.writers.index(w) for _, _, w in valid]),
        )
        prev = torch.zeros((len(valid), 1, 5))
        prev[:, 0, 2] = 1
        xy, events = [], []
        hidden = None
        done = torch.zeros(len(valid), dtype=torch.bool)
        for step in range(MAX_POINTS):
            coords, logits, hidden = self(prev, condition, torch.tensor([step]), hidden)
            event = logits.argmax(-1)
            p = coords.clamp(-0.72, 0.72)
            prev = torch.cat((p, nn.functional.one_hot(event, 3).float()), -1)
            xy.append(p[:, 0].numpy())
            events.append(event[:, 0].numpy())
            done |= event[:, 0] == 2
            if done.all():
                break
        for j, (i, _, _) in enumerate(valid):
            p, e = np.asarray(xy)[:, j], np.asarray(events)[:, j]
            stop = np.flatnonzero(e == 2)
            eos = bool(len(stop))
            n = int(stop[0]) + 1 if eos else len(e)
            paths = np.split(p[:n], np.flatnonzero(e[: n - 1] == 1) + 1)
            strokes = [s for s in paths if len(s)]
            valid_decode = (
                eos and np.ptp(p[:n], axis=0).max() >= 0.2 and 1 <= len(strokes) <= 36
            )
            info = {
                "eos": eos,
                "accepted": bool(valid_decode),
                "strokes": len(strokes),
                "points": n,
            }
            outputs[i] = (normalize(strokes) if valid_decode else None, info)
        return outputs


def loss(model, coords, events, labels, styles, *, noise=0.0):
    seq = torch.cat((coords, nn.functional.one_hot(events.clamp(0), 3).float()), -1)
    start = torch.zeros((len(seq), 1, 5))
    start[:, 0, 2] = 1
    previous = torch.cat((start, seq[:, :-1]), dim=1)
    if noise:
        previous[:, 1:, :2] += noise * torch.randn_like(previous[:, 1:, :2])
    xy, logits, _ = model(
        previous, model.condition(labels, styles), torch.arange(coords.size(1))
    )
    keep = events >= 0
    spatial = nn.functional.smooth_l1_loss(xy[keep], coords[keep], beta=0.055)
    weight = torch.tensor([1.0, 2.5, 3.2])
    lifting = nn.functional.cross_entropy(logits.transpose(1, 2), events, weight=weight)
    return spatial + 0.15 * lifting


def train(records, output, epochs=110):
    torch.set_num_threads(2)
    torch.manual_seed(20513)
    train_rows = [s for s in records if s.source == "Tegaki" and s.split == "train"]
    valid_rows = [
        s for s in records if s.source == "Tegaki" and s.split == "validation"
    ]
    chars = sorted({s.character for s in train_rows})
    writers = sorted({s.writer for s in train_rows})
    model = Direct(chars, writers)
    x, v = batch(train_rows, chars, writers), batch(valid_rows, chars, writers)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = float("inf")
    started = perf_counter()
    for epoch in range(epochs):
        model.train()
        for group in torch.randperm(len(train_rows)).split(40):
            opt.zero_grad()
            value = loss(model, *(a[group] for a in x), noise=0.009)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            score = loss(model, *v).item()
        if score < best:
            best = score
            with BytesIO() as checkpoint:
                torch.save(
                    {
                        "characters": chars,
                        "writers": writers,
                        "weights": model.state_dict(),
                        "epoch": epoch + 1,
                        "validation": best,
                    },
                    checkpoint,
                )
                atomic_bytes(output, checkpoint.getvalue())
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(
                "direct",
                epoch + 1,
                round(score, 5),
                round(perf_counter() - started, 1),
                flush=True,
            )
    return load(output)


def load(file):
    torch.set_num_threads(2)
    saved = torch.load(file, map_location="cpu", weights_only=True)
    model = Direct(saved["characters"], saved["writers"])
    model.load_state_dict(saved["weights"])
    return model.eval()
