"""Recover image paths without requiring recognition, training, or a character template."""

from functools import lru_cache
from itertools import combinations, pairwise

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

from ..geometry import arc_samples, evaluate
from ..phase23.geometry import polyline
from ..phase31.graph import Skeleton
from ..phase31.metrics import apply


def length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def direction(path, radius):
    distances = np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))
    i = min(np.searchsorted(distances, max(2, radius)) + 1, len(path) - 1)
    vector = path[i] - path[0]
    return vector / max(np.linalg.norm(vector), 1e-9)


def prune(graph, radius, threshold):
    removed = []
    for i, ids in enumerate(graph.edges):
        if len(ids) < 2:
            continue
        for edge in (ids, ids[::-1]):
            tip, hub = edge[0], edge[-1]
            if graph.degree[tip] != 1 or graph.degree[hub] < 3:
                continue
            # Only trim a thin, short terminal inside a locally thick junction.
            # Detached dots, loops and terminal-to-terminal paths cannot qualify.
            if (
                length(graph.points[edge]) < threshold * radius[hub]
                and max(radius[edge[:-1]]) < 0.72 * radius[hub]
            ):
                removed.append(i)
    # Preserve at least two incident edges even when several tips qualify together.
    kept_degree = graph.degree.copy()
    accepted = set()
    for i in sorted(
        set(removed), key=lambda k: (length(graph.points[graph.edges[k]]), k)
    ):
        a, b = graph.edges[i][0], graph.edges[i][-1]
        hub = a if graph.degree[a] >= 3 else b
        if kept_degree[hub] > 2:
            kept_degree[hub] -= 1
            accepted.add(i)
    return accepted


def structural_directions(glyph, inverse):
    if glyph is None:
        return np.empty((0, 2))
    result = []
    for stroke in glyph.strokes:
        p = arc_samples(stroke.cubics, 13) @ inverse[:2, :2].T
        vectors = np.diff(p, axis=0)
        norm = np.linalg.norm(vectors, axis=1)
        result.extend(vectors[norm > 1e-6] / norm[norm > 1e-6, None])
    return np.asarray(result).reshape(-1, 2)


def connect(graph, widths, edges, guide=None):
    """Pair half-edges at existing junctions. Never synthesize a bridge over a gap."""
    ports = {}
    for i in edges:
        ids = graph.edges[i]
        if len(ids) >= 2 and ids[0] != ids[-1]:
            for side, path in enumerate((ids, ids[::-1])):
                ports.setdefault(path[0], {})[i, side] = path

    links, junctions = {}, []
    for vertex, group in ports.items():
        if len(group) < 2:
            continue
        keys = tuple(sorted(group))
        costs = {}
        for a, b in combinations(keys, 2):
            paths = [group[a], group[b]]
            r = widths[vertex]
            rays = [direction(graph.points[path], r) for path in paths]
            short = [direction(graph.points[path], max(2, r * 0.45)) for path in paths]
            bend = 1 + float(rays[0] @ rays[1])
            inner_bend = 1 + float(short[0] @ short[1])
            wa, wb = [np.median(widths[path[1 : min(len(path), 5)]]) for path in paths]
            cost = 0.64 * bend + 0.24 * inner_bend + 0.12 * abs(np.log(wa / wb))
            if guide is not None and guide.size:
                # Orientation support only. No reference coordinates enter the geometry.
                cost += 0.14 * (1 - max(abs(guide @ rays[0])))
            if cost < 0.48:
                costs[a, b] = float(cost)

        table = tuple(sorted(costs.items()))

        @lru_cache(None)
        def pair(remaining, local_costs=table):
            lookup = dict(local_costs)
            if not remaining:
                return 0.0, ()
            x, *rest = remaining
            score, pairs = pair(tuple(rest))
            best = (score + 0.25, pairs)
            for y in rest:
                if (x, y) not in lookup:
                    continue
                score, pairs = pair(tuple(z for z in rest if z != y))
                candidate = (score + lookup[x, y], ((x, y), *pairs))
                best = min(best, candidate)
            return best

        if len(keys) > 12:
            junctions.append(
                {"point": graph.points[vertex].tolist(), "status": "too_many_ports"}
            )
            continue
        _, pairs = pair(keys)
        for a, b in pairs:
            # Across different valid pairings, weak evidence leaves the junction unresolved.
            alternatives = [
                v for ab, v in costs.items() if ab != (a, b) and (a in ab or b in ab)
            ]
            margin = min([0.5, *alternatives]) - costs[a, b]
            if margin >= 0.055:
                links[a], links[b] = b, a
            junctions.append(
                {
                    "point": graph.points[vertex].tolist(),
                    "edges": [a[0], b[0]],
                    "margin": margin,
                    "status": "linked" if margin >= 0.055 else "ambiguous",
                }
            )
    unused = set(edges)
    routes = []
    starts = [(i, side) for i in edges for side in range(2)]
    for start in sorted(starts, key=lambda key: (key in links, key)):
        i, side = start
        ids, signed = [], []
        while i in unused:
            unused.remove(i)
            edge = graph.edges[i]
            edge = edge[::-1] if side else edge
            ids.extend(edge[1:] if ids else edge)
            signed.append((-1 if side else 1) * (i + 1))
            if (i, 1 - side) not in links:
                break
            i, side = links[i, 1 - side]
        if ids:
            routes.append((graph.points[ids], signed))
    return routes, junctions


def curve(path, ink, tolerance):
    reduced = approximate_polygon(path, tolerance=0.24)
    straight = polyline(reduced)
    if len(reduced) < 3:
        return straight, 0
    curved = polyline(reduced, smooth=True)
    if curved.shape != straight.shape:
        return straight, len(straight)
    checks = np.linspace(0, 1, 17)
    dense = np.concatenate([a + checks[:, None] * (b - a) for a, b in pairwise(path)])
    tree = cKDTree(dense)
    fallback = 0
    for i, segment in enumerate(curved):
        q = evaluate(segment[None], checks)
        x, y = np.floor(q).astype(int).T
        h, w = ink.shape
        if (
            tree.query(q)[0].max() > tolerance
            or np.any((x < 0) | (x >= w) | (y < 0) | (y >= h))
            or not ink[y, x].all()
        ):
            curved[i] = straight[i]
            fallback += 1
    return curved, fallback


def native_geometry(mask, options, glyph, inverse):
    skeleton = skeletonize(mask, method="zhang")
    graph = Skeleton.from_mask(skeleton)
    x, y = np.floor(graph.points).astype(int).T
    radii = distance_transform_edt(mask)[y, x]
    removed = prune(graph, radii, options["branch_radius_ratio"])
    all_edges = list(range(len(graph.edges)))
    active = [i for i in all_edges if i not in removed]
    variants = {
        "B": ([(p, [i + 1]) for i, p in enumerate(graph.branches())], []),
        "C": ([(graph.points[graph.edges[i]], [i + 1]) for i in active], []),
        "D": connect(graph, radii, active),
        "E": connect(graph, radii, active, structural_directions(glyph, inverse)),
    }
    return graph, radii, removed, variants


def original_crop(page, box):
    corners = apply(
        np.array([[x, y] for x in box[::2] for y in box[1::2]]), page.inverse
    )
    low = np.maximum(np.floor(corners.min(0)).astype(int), 0)
    high = np.minimum(np.ceil(corners.max(0)).astype(int), page.original_rgb.size)
    x, y = low
    r, b = high
    yy, xx = np.indices((b - y, r - x))
    transform = page.matrix.copy()
    transform[:2, 2] = apply(low, page.matrix) - box[:2]
    working = apply(np.stack((xx + 0.5, yy + 0.5), axis=-1), transform)
    size = np.asarray(box[2:]) - box[:2]
    inside = np.all((working >= 0) & (working < size), axis=-1)
    return page.raw_clean[y:b, x:r] & inside, transform, [*low.tolist(), *high.tolist()]
