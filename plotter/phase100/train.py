"""CPU-scale experiments for ordered XY, with checkpoint and NumPy inference export."""

import argparse
import json
import resource
import tomllib
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from ..data import Reference
from .data import (
    FEATURES,
    POINTS,
    STROKES,
    array,
    partition,
    read_lod,
    style_features,
    tegaki_rows,
)

NXY = POINTS * STROKES * 2


class Dense(nn.Module):
    def __init__(self, nchars, latent=0, styled=False):
        super().__init__()
        self.latent = latent
        self.styled = styled
        self.embedding = nn.Embedding(nchars, 48) if not latent else None
        self.encoder = (
            nn.Sequential(
                nn.Linear(NXY + STROKES, 160), nn.GELU(), nn.Linear(160, latent)
            )
            if latent
            else None
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent or 48 + FEATURES * styled, 160),
            nn.GELU(),
            nn.Linear(160, 192),
            nn.GELU(),
            nn.Linear(192, NXY + STROKES),
        )

    def forward(self, x, count, char, style, structure):
        if self.encoder is not None:
            mask = nn.functional.one_hot(count - 1, STROKES)
            inp = self.encoder(torch.cat((x.flatten(1), mask), dim=1))
        else:
            inp = self.embedding(char)
            if self.styled:
                inp = torch.cat((inp, style), dim=1)
        return self.decoder(inp)


class StrokeTransformer(nn.Module):
    def __init__(self, nchars, ntags):
        super().__init__()
        self.char = nn.Embedding(nchars, 64)
        self.tag = nn.Embedding(ntags, 64)
        self.position = nn.Parameter(torch.randn(1, STROKES, 64) * 0.09)
        self.style = nn.Linear(FEATURES, 64)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                64, 4, 112, batch_first=True, dropout=0.05, activation="gelu"
            ),
            2,
        )
        self.xy = nn.Linear(64, POINTS * 2)
        self.count = nn.Linear(64, STROKES)

    def forward(self, x, count, char, style, structure):
        if self.training:
            char = char.masked_fill(
                torch.rand(char.shape, device=char.device) < 0.26, 0
            )
        v = self.blocks(
            self.tag(structure)
            + self.position
            + self.char(char)[:, None]
            + self.style(style)[:, None]
        )
        return torch.cat((self.xy(v).flatten(1), self.count(v.mean(1))), dim=1)


def objective(output, x, count, regularity=0.0):
    pred = output[:, :NXY].reshape_as(x)
    keep = (torch.arange(STROKES, device=x.device)[None, :] < count[:, None])[
        :, :, None, None
    ]
    target = nn.functional.smooth_l1_loss(pred, x, beta=0.06, reduction="none")
    d = torch.diff(pred, dim=2) - torch.diff(x, dim=2)
    dd = torch.diff(d, dim=2)
    denom = keep.sum().clamp(min=1) * POINTS * 2
    xy = (target * keep).sum() / denom
    curve = ((d.abs() * keep).sum() + 0.45 * (dd.abs() * keep).sum()) / denom
    pred_bend = torch.linalg.vector_norm(torch.diff(pred, n=2, dim=2), dim=-1)
    target_bend = torch.linalg.vector_norm(torch.diff(x, n=2, dim=2), dim=-1)
    excess = (torch.relu(pred_bend - target_bend - 0.004) * keep[..., 0]).sum() / denom
    return (
        xy
        + 0.55 * curve
        + regularity * excess
        + 0.055 * nn.functional.cross_entropy(output[:, NXY:], count - 1)
    )


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("phase100.toml"))
    cli.add_argument("--out", type=Path, default=Path("runs/phase10.0"))
    args = cli.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    conf = tomllib.loads(args.config.read_text())["study"]
    torch.manual_seed(conf["seed"])
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = args.config.resolve().parent
    rows = list(read_lod(root / conf["lod"]))
    folds = partition(rows, conf["withheld"], conf["calibration"])
    with (out / "dataset.jsonl").open("w") as fp:
        for split, records in folds.items():
            for row in records:
                fp.write(json.dumps(row | {"split": split}, ensure_ascii=False) + "\n")
    train = folds["train"]
    charset = {c: i + 1 for i, c in enumerate(sorted({r["character"] for r in train}))}
    calibration = conf["calibration"]
    by_writer = defaultdict(list)
    for r in train + folds["support"]:
        if r["character"] in calibration:
            by_writer[r["writer"]].append(r)
    styles = {k: style_features(v) for k, v in by_writer.items()}
    allchars = {r["character"] for r in rows}
    with Reference(root / "data/kanjivg.zip") as ref:
        tags = {
            c: [s.kind or "unknown-stroke" for s in ref.read(c).strokes][:STROKES]
            for c in sorted(allchars)
            if ref.has(c)
        }
    vocab = {
        v: i + 1
        for i, v in enumerate(sorted({v for c in charset for v in tags.get(c, [])}))
    }
    coded = {
        c: ([vocab.get(t, 0) for t in seq] + [0] * STROKES)[:STROKES]
        for c, seq in tags.items()
    }

    def tensors(records):
        xy, count = zip(*(array(r) for r in records), strict=True)
        chars = [charset.get(r["character"], 0) for r in records]
        style = [
            styles.get(r["writer"], np.zeros(FEATURES, np.float32)) for r in records
        ]
        structure = [coded.get(r["character"], [0] * STROKES) for r in records]
        return [
            torch.as_tensor(np.asarray(v), device=device)
            for v in (xy, count, chars, style, structure)
        ]

    data = tensors(train)
    valid = tensors(folds["validation"])
    models = {
        "D8": Dense(len(charset) + 1, 8),
        "D32": Dense(len(charset) + 1, 32),
        "E": Dense(len(charset) + 1),
        "F": Dense(len(charset) + 1, styled=True),
        "G": StrokeTransformer(len(charset) + 1, len(vocab) + 1),
    }
    with torch.random.fork_rng(devices=[]):
        models["F-reg"] = Dense(len(charset) + 1, styled=True)
    curves = []
    predictions = {}
    metadata = {}
    for label, model in models.items():
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
        best = float("inf")
        selected = None
        best_epoch = 0
        start = perf_counter()
        for epoch in range(conf["epochs"]):
            model.train()
            for ids in torch.randperm(len(train), device=device).split(48):
                batch = [t[ids] for t in data]
                loss = objective(
                    model(*batch),
                    *batch[:2],
                    regularity=1.6 if label == "F-reg" else 0.0,
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                opt.step()
            model.eval()
            with torch.no_grad():
                val = float(objective(model(*valid), *valid[:2]))
                fit = float(objective(model(*data), *data[:2]))
            curves.append(
                {"model": label, "epoch": epoch + 1, "train": fit, "validation": val}
            )
            if val < best:
                selected = {
                    k: t.detach().cpu().clone() for k, t in model.state_dict().items()
                }
                best = val
                best_epoch = epoch + 1
        elapsed = perf_counter() - start
        model.load_state_dict(selected)
        ckpt = out / f"{label}.pt"
        torch.save(selected, ckpt)
        times = perf_counter()
        predictions[label] = {}
        with torch.no_grad():
            if label == "D32":

                def encode(group, encoder=model.encoder):
                    return encoder(
                        torch.cat(
                            (
                                group[0].flatten(1),
                                nn.functional.one_hot(group[1] - 1, STROKES),
                            ),
                            dim=1,
                        )
                    )

                quantum = (
                    torch.quantile(encode(data).abs(), 0.99, dim=0).clamp(min=1e-6)
                    / 127
                )
                predictions["D32-Q8"] = {}
            for key, records in folds.items():
                if key in {"train", "support", "validation"}:
                    continue
                batch = tensors(records)
                raw = model(*batch).cpu().numpy()
                quantized = (
                    model.decoder(
                        (encode(batch) / quantum).round().clamp(-127, 127) * quantum
                    )
                    .cpu()
                    .numpy()
                    if label == "D32"
                    else None
                )
                for row, result in zip(records, raw, strict=True):
                    if (
                        not label.startswith("D")
                        and label != "G"
                        and row["character"] not in charset
                    ):
                        continue
                    count = int(result[NXY:].argmax()) + 1
                    predictions[label][row["id"]] = (
                        result[:NXY]
                        .reshape(STROKES, POINTS, 2)[:count]
                        .round(6)
                        .tolist()
                    )
                if quantized is not None:
                    for row, result in zip(records, quantized, strict=True):
                        count = int(result[NXY:].argmax()) + 1
                        predictions["D32-Q8"][row["id"]] = (
                            result[:NXY]
                            .reshape(STROKES, POINTS, 2)[:count]
                            .round(6)
                            .tolist()
                        )
        metadata[label] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "best_epoch": best_epoch,
            "seconds": elapsed,
            "loss": best,
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "inference_seconds": perf_counter() - times,
            "sha256": sha256(ckpt.read_bytes()).hexdigest(),
        }
        print(label, metadata[label], flush=True)
    neural = {
        label: {k: v.numpy().tolist() for k, v in models[label].state_dict().items()}
        for label in ("E", "F")
    }
    bank = defaultdict(lambda: defaultdict(list))
    for r in train:
        bank[r["writer"]][r["character"]].append(
            {k: r[k] for k in ("source", "id", "paths")}
        )
    if (root / conf["tegaki"]).is_file():
        for r in tegaki_rows(root / conf["tegaki"]):
            if r["original_fold"] == "train":
                bank[r["writer"]][r["character"]].append(
                    {k: r[k] for k in ("source", "id", "paths")}
                )
    save_json(
        out / "studio.json",
        {
            "schema": "potter-phase100/1",
            "charset": charset,
            "bank": bank,
            "styles": {k: v.tolist() for k, v in styles.items()},
            "model": neural,
        },
    )
    save_json(out / "predictions.json", predictions)
    save_json(
        out / "training.json",
        {
            "models": metadata,
            "counts": {k: len(v) for k, v in folds.items()},
            "device": str(device),
            "charset": charset,
            "framework": torch.__version__,
            "writers": dict(Counter(r["writer"] for r in rows)),
            "curve": curves,
        },
    )
    save_json(
        out / "capture-manifest.json",
        {
            c: sorted(r["id"] for r in rows if r["character"] == c)
            for c in sorted(allchars)
        },
    )


if __name__ == "__main__":
    main()
