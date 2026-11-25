"""A small typed message-passing model for placements and ordered local paths."""

import numpy as np
import torch
from torch import nn

from .tree import connections, dimensions

SAMPLES = 9
TARGET = 4 + 2 * SAMPLES
EDGE_TYPES = 6


def graph_edges(tree):
    nodes, boxes = tree["nodes"], tree["boxes"]
    edges = []

    def add(a, b, k):
        scale = dimensions(boxes[max(nodes[b].parent, 0)])
        loc = (boxes[a].mean(0) - boxes[b].mean(0)) / scale
        empty = (
            np.maximum(
                np.maximum(boxes[a, 0] - boxes[b, 1], boxes[b, 0] - boxes[a, 1]), 0.0
            )
            / scale
        )
        edges.append((a, b, k, np.r_[loc, empty]))

    for i, node in enumerate(nodes[1:], 1):
        add(node.parent, i, 0)
        add(i, node.parent, 1)
    for siblings in tree["children"]:
        for a in siblings:
            for b in siblings:
                if a != b:
                    overlap = np.minimum(boxes[a, 1], boxes[b, 1]) - np.maximum(
                        boxes[a, 0], boxes[b, 0]
                    )
                    add(a, b, 2 if np.any(overlap < 0) else 3)
    sticks = {
        node.indexes[0]: i for i, node in enumerate(nodes) if node.kind == "stroke"
    }
    for a, b, cross, _ in connections(tree["samples"]):
        add(sticks[a], sticks[b], 4 if cross else 5)
        add(sticks[b], sticks[a], 4 if cross else 5)
    return edges


class Message(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.edge = nn.Linear(EDGE_TYPES + 4, hidden)
        self.local = nn.Linear(hidden, hidden)
        self.mix = nn.Linear(hidden * 2, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x, src, dst, edges):
        signal = torch.tanh(self.local(x[src]) + self.edge(edges))
        total = torch.zeros_like(x).index_add_(0, dst, signal)
        count = torch.zeros((len(x), 1), dtype=x.dtype).index_add_(
            0, dst, torch.ones((len(dst), 1), dtype=x.dtype)
        )
        return self.norm(
            x
            + torch.tanh(self.mix(torch.cat((x, total / count.clamp_min(1.0)), dim=1)))
        )


class HierarchyNetwork(nn.Module):
    def __init__(self, features, hidden=48):
        super().__init__()
        self.embed = nn.Linear(features, hidden)
        self.layers = nn.ModuleList([Message(hidden) for _ in range(3)])
        self.output = nn.Linear(hidden, TARGET)

    def forward(self, x, src, dst, edges):
        x = torch.tanh(self.embed(x))
        for layer in self.layers:
            x = layer(x, src, dst, edges)
        return self.output(x)


def batch(items):
    x = []
    pairs = []
    attrs = []
    values = []
    weights = []
    start = 0
    for item in items:
        structure = item["tree"]
        desc = structure["features"]
        x.extend(desc)
        for a, b, k, loc in item["edges"]:
            pairs.append((start + a, start + b))
            attrs.append(np.r_[np.eye(EDGE_TYPES)[k], loc])
        if "target" in item:
            values.extend(item["target"])
            for node in structure["nodes"]:
                weights.append(
                    np.r_[
                        np.full(4, item["confidence"]),
                        np.full(
                            2 * SAMPLES,
                            0.55 * item["confidence"] if node.kind == "stroke" else 0.0,
                        ),
                    ]
                )
        start += len(desc)
    edge_axis = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    inputs = (
        torch.tensor(np.asarray(x), dtype=torch.float32),
        torch.from_numpy(edge_axis[:, 0]),
        torch.from_numpy(edge_axis[:, 1]),
        torch.tensor(
            np.asarray(attrs).reshape(-1, EDGE_TYPES + 4), dtype=torch.float32
        ),
    )
    target = (
        torch.tensor(np.asarray(values), dtype=torch.float32),
        torch.tensor(np.asarray(weights), dtype=torch.float32),
    )
    return inputs, target


def train_graph(fit, validation, seed):
    torch.manual_seed(seed)
    net = HierarchyNetwork(fit[0]["tree"]["features"].shape[1])
    optim = torch.optim.AdamW(net.parameters(), lr=0.0022, weight_decay=0.008)
    rng = np.random.default_rng(seed)
    check = batch(validation)
    best = None
    learning = []
    for epoch in range(28):
        train_losses = []
        net.train()
        order = rng.permutation(len(fit))
        for i in range(0, len(order), 24):
            x, (y, w) = batch([fit[j] for j in order[i : i + 24]])
            optim.zero_grad()
            loss = ((net(*x) - y).square() * w).sum() / w.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.4)
            optim.step()
            train_losses.append(loss.item())
        net.eval()
        with torch.inference_mode():
            vp, (y, w) = check
            risk = float(((net(*vp) - y).square() * w).sum() / w.sum())
        learning.append(
            {
                "epoch": epoch + 1,
                "training": float(np.mean(train_losses)),
                "validation": risk,
            }
        )
        if best is None or risk < best[0]:
            best = (
                risk,
                epoch + 1,
                {k: v.detach().tolist() for k, v in net.state_dict().items()},
            )
    return {
        "weights": best[2],
        "features": fit[0]["tree"]["features"].shape[1],
        "validation_epoch": best[1],
        "curve": learning,
    }


def load_graph(saved):
    net = HierarchyNetwork(saved["features"])
    net.load_state_dict(
        {k: torch.tensor(v, dtype=torch.float32) for k, v in saved["weights"].items()}
    )
    net.eval()
    return net


def predict_graph(network, tree):
    x, _ = batch([{"tree": tree, "edges": tree.get("edges") or graph_edges(tree)}])
    with torch.inference_mode():
        return network(*x).numpy()
