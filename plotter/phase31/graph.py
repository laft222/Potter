"""Trace every edge of a thinned ink image and match observed paths to stroke labels."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist
from skimage.measure import approximate_polygon

from ..geometry import arc_samples
from ..phase23.geometry import polyline


@dataclass
class Skeleton:
    points: np.ndarray
    neighbors: list
    edges: list

    @classmethod
    def from_mask(cls, mask):
        pixels = [tuple(p) for p in np.argwhere(mask)]
        index = {pixel: i for i, pixel in enumerate(pixels)}
        near = [[] for _ in pixels]
        for i, (y, x) in enumerate(pixels):
            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                j = index.get((y + dy, x + dx))
                if j is None:
                    continue
                # Suppress a diagonal shortcut when an orthogonal connection already exists.
                if dy and dx and ((y + dy, x) in index or (y, x + dx) in index):
                    continue
                near[i].append(j)
                near[j].append(i)
        unused = {(min(i, j), max(i, j)) for i, ns in enumerate(near) for j in ns}
        edges = []

        def walk(start, second):
            path = [start, second]
            unused.remove(tuple(sorted((start, second))))
            while len(near[path[-1]]) == 2:
                a, b = path[-2:]
                c = next(j for j in near[b] if j != a)
                key = tuple(sorted((b, c)))
                if key not in unused:
                    break
                path.append(c)
                unused.remove(key)
            return path

        for i, ns in enumerate(near):
            if not ns:
                edges.append([i])
            elif len(ns) != 2:
                for j in ns:
                    if tuple(sorted((i, j))) in unused:
                        edges.append(walk(i, j))
        while unused:
            edges.append(walk(*min(unused)))
        points = np.asarray(pixels, dtype=float).reshape(-1, 2)[:, ::-1] + 0.5
        return cls(points, near, edges)

    @property
    def degree(self):
        return np.array([len(ns) for ns in self.neighbors])

    def branches(self):
        return [self.points[e] for e in self.edges]

    def route(self, signed_ids):
        chain = []
        for value in signed_ids:
            if type(value) is not int or not 1 <= abs(value) <= len(self.edges):
                raise ValueError("枝番号が監査画像に存在しません")
            edge = self.edges[abs(value) - 1]
            edge = edge if value > 0 else edge[::-1]
            if chain and chain[-1] != edge[0]:
                raise ValueError(
                    "枝の端点が接続していません。逆方向は負の枝番号を使います"
                )
            chain.extend(edge[1:] if chain else edge)
        return self.points[chain]


def vectorize(points):
    return polyline(approximate_polygon(points, tolerance=0.34))


def correspondence(graph, references, overrides):
    """Rank graph walks with KanjiVG endpoints/shape. Output geometry stays on the image graph."""
    if not len(graph.points):
        return []
    expected = [arc_samples(path, 25) for path in references]
    joined = np.concatenate(expected)
    low, high = graph.points.min(0), graph.points.max(0)
    gspan = np.maximum(high - low, 1)
    alignment = gspan / np.maximum(np.ptp(joined, axis=0), 1)
    midpoint = (joined.max(0) + joined.min(0)) / 2
    a = np.repeat(np.arange(len(graph.points)), graph.degree)
    b = np.array([j for ns in graph.neighbors for j in ns], dtype=int)
    edge_lengths = np.linalg.norm(graph.points[a] - graph.points[b], axis=1)
    cell = max(gspan)
    draws = []
    for number, target in enumerate(expected, 1):
        if str(number) in overrides:
            route = overrides[str(number)]
            points = graph.route(route)
            if len(points):
                draws.append((number, points, {"mode": "manual", "branches": route}))
            continue
        guide = (target - midpoint) * alignment + (low + high) / 2
        if not len(b):
            if number == 1 and len(expected) == 1:
                draws.append((1, graph.points[[0]], {"mode": "single_pixel"}))
            continue
        offset = cdist(graph.points, guide).min(1)
        endpoint = cdist(guide[[0, -1]], graph.points)
        starts, ends = np.argsort(endpoint, axis=1, kind="stable")[:, :6]
        costs = edge_lengths * (1.0 + 0.055 * (offset[a] + offset[b]) / 2)
        adjacency = csr_matrix((costs, (a, b)), shape=(len(graph.points),) * 2)
        distances, predecessors = dijkstra(
            adjacency, indices=starts, return_predecessors=True
        )
        candidates = []
        size = np.linalg.norm(np.diff(guide, axis=0), axis=1).sum()
        for row, start in enumerate(starts):
            for end in ends:
                if start == end or not np.isfinite(distances[row, end]):
                    continue
                if max(endpoint[0, start], endpoint[1, end]) > max(4, cell * 0.29):
                    continue
                ids = [int(end)]
                while ids[-1] != start:
                    ids.append(int(predecessors[row, ids[-1]]))
                points = graph.points[ids[::-1]]
                length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
                if length < 0.28 * size or length > max(1.8 * size, 4):
                    continue
                score = (
                    endpoint[0, start]
                    + endpoint[1, end]
                    + 0.33 * abs(size - length)
                    + 0.55 * offset[ids].mean()
                )
                candidates.append((float(score), points))
        if candidates:
            candidates.sort(key=lambda entry: entry[0])
            score, points = candidates[0]
            draws.append(
                (
                    number,
                    points,
                    {
                        "mode": "inferred",
                        "cost": score,
                        "next_cost_gap": candidates[1][0] - score
                        if len(candidates) > 1
                        else None,
                    },
                )
            )
    return draws
