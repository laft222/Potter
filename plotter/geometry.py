"""Continuous Bézier geometry in a 109×109, y-down writing cell."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.spatial.distance import cdist

CELL = 109.0
CENTER = CELL / 2
WIDTH_KNOTS = np.linspace(0, 1, 7)
GLOBAL_IDENTITY = np.zeros(6)
STROKE_IDENTITY = np.zeros(8)


def xy(value: complex) -> tuple[float, float]:
    return value.real, value.imag


def basis(t):
    t = np.asarray(t)
    u = 1 - t
    return np.stack((u**3, 3 * t * u**2, 3 * t**2 * u, t**3), axis=-1)


def evaluate(cubics, t):
    t = np.asarray(t)
    position = np.clip(t, 0, 1) * len(cubics)
    index = np.minimum(position.astype(int), len(cubics) - 1)
    return np.einsum("...i,...ij->...j", basis(position - index), cubics[index])


def sample_times(cubics, spacing=1.25):
    lengths = np.linalg.norm(np.diff(cubics, axis=1), axis=-1).sum(axis=1)
    counts = np.clip(np.ceil(lengths / spacing).astype(int), 4, 100)
    times = [(i + np.arange(n) / n) / len(cubics) for i, n in enumerate(counts)]
    return np.concatenate([*times, [1.0]])


def arc_samples(cubics, count=13):
    points = evaluate(cubics, sample_times(cubics, .8))
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    positions = np.linspace(0, arc[-1], count)
    return np.column_stack([np.interp(positions, arc, points[:, i]) for i in range(2)])


def glyph_transform(points, params):
    tx, ty, sx, sy, skew_x, skew_y = params
    matrix = np.array([[1 + sx / CELL, skew_x / CELL], [skew_y / CELL, 1 + sy / CELL]])
    return CENTER + (points - CENTER) @ matrix.T + [tx, ty]


@dataclass(frozen=True)
class Stroke:
    id: str
    kind: str | None
    component_path: tuple[str, ...]
    cubics: np.ndarray

    @cached_property
    def center(self):
        return arc_samples(self.cubics).mean(axis=0)

    @cached_property
    def times(self):
        return sample_times(self.cubics)

    @cached_property
    def points(self):
        return evaluate(self.cubics, self.times)


@dataclass(frozen=True)
class Glyph:
    character: str
    strokes: tuple[Stroke, ...]
    components: tuple[dict, ...]
    source: dict

    @cached_property
    def relationships(self):
        return tuple(relationships(self.strokes))


@dataclass(frozen=True)
class Relation:
    first: int
    second: int
    t_first: float
    t_second: float
    kind: str
    gap: np.ndarray


def proper_crossings(a, b):
    """Return segment-index pairs with a transverse intersection."""
    left = np.diff(a, axis=0)[:, None, :]
    right = np.diff(b, axis=0)[None, :, :]
    between = b[None, :-1, :] - a[:-1, None, :]
    denom = left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (between[..., 0] * right[..., 1] - between[..., 1] * right[..., 0]) / denom
        u = (between[..., 0] * left[..., 1] - between[..., 1] * left[..., 0]) / denom
    return np.argwhere((abs(denom) > 1e-8) & (t >= 0) & (t < 1) & (u >= 0) & (u < 1)), t, u


def relationships(strokes):
    for first, a in enumerate(strokes):
        for second in range(first + 1, len(strokes)):
            b = strokes[second]
            crosses, fractions_a, fractions_b = proper_crossings(a.points, b.points)
            anchors = []
            for i, j in crosses:
                ta = a.times[i] + fractions_a[i, j] * (a.times[i+1] - a.times[i])
                tb = b.times[j] + fractions_b[i, j] * (b.times[j+1] - b.times[j])
                anchors.append((ta, tb, "crossing"))
            if not anchors:
                distances = cdist(a.points, b.points)
                i, j = np.unravel_index(distances.argmin(), distances.shape)
                gap = distances[i, j]
                endpoint = i in (0, len(a.times) - 1) or j in (0, len(b.times) - 1)
                kind = "connection" if gap <= 3 and endpoint else "relative_position"
                anchors.append((a.times[i], b.times[j], kind))
            for ta, tb, kind in anchors:
                yield Relation(first, second, float(ta), float(tb), kind,
                               evaluate(a.cubics, ta) - evaluate(b.cubics, tb))


def global_design(points):
    x, y = ((points - CENTER) / CELL).T
    zero = np.zeros_like(x)
    one = np.ones_like(x)
    return np.stack(
        (np.stack((one, zero, x, zero, y, zero), axis=1),
         np.stack((zero, one, zero, y, zero, x), axis=1)),
        axis=1,
    )


def stroke_design(stroke, points, t):
    x, y = ((points - stroke.center) / CELL).T
    zero = np.zeros_like(x)
    one = np.ones_like(x)
    left, right = basis(t)[:, 1:3].T
    return np.stack(
        (np.stack((one, zero, x, -y, left, zero, right, zero), axis=1),
         np.stack((zero, one, y, x, zero, left, zero, right), axis=1)),
        axis=1,
    )


def deform(stroke, global_params, local_params):
    """Apply affine and similarity terms and a single smooth cubic displacement field."""
    cubics = stroke.cubics
    x, y, scale, rotation = local_params[:4]
    similarity = np.array([[scale, -rotation], [rotation, scale]]) / CELL
    transformed = glyph_transform(cubics, global_params)
    transformed += (cubics - stroke.center) @ similarity.T + [x, y]

    field = np.array([[0, 0], local_params[4:6], local_params[6:8], [0, 0]])
    n = len(cubics)
    knots = np.linspace(0, 1, n + 1)
    values = basis(knots) @ field
    # Hermite-to-Bézier conversion restricts the cubic field to each source segment.
    diffs = 3 * np.diff(field, axis=0)
    t = knots[:, None]
    derivative = (1-t)**2 * diffs[0] + 2*t*(1-t)*diffs[1] + t**2 * diffs[2]
    transformed += np.stack(
        (values[:-1], values[:-1] + derivative[:-1] / (3*n),
         values[1:] - derivative[1:] / (3*n), values[1:]), axis=1,
    )
    return transformed


def project_structure(glyph, global_params, local_params):
    """Correct stroke translations by least squares while retaining the local shapes."""
    if not glyph.relationships:
        return local_params.copy()
    curves = [deform(s, global_params, p) for s, p in zip(glyph.strokes, local_params)]
    count = len(curves)
    design = list(np.eye(count))
    targets = list(np.zeros((count, 2)))
    for relation in glyph.relationships:
        i, j = relation.first, relation.second
        weight = {"crossing": 4, "connection": 3, "relative_position": .35}[relation.kind]
        row = np.zeros(count)
        row[i], row[j] = weight, -weight
        delta = evaluate(curves[i], relation.t_first) - evaluate(curves[j], relation.t_second)
        global_gap = glyph_transform(CENTER + relation.gap, global_params)
        global_gap -= glyph_transform(np.full(2, CENTER), global_params)
        design.append(row)
        targets.append(weight * (global_gap - delta))
    corrected = local_params.copy()
    corrected[:, :2] += np.linalg.lstsq(design, targets, rcond=None)[0]
    return corrected


def stroke_descriptor(glyph, index):
    stroke = glyph.strokes[index]
    points = arc_samples(stroke.cubics, 9)
    relative = (points - stroke.center) / CELL
    length = np.linalg.norm(np.diff(stroke.points, axis=0), axis=1).sum() / CELL
    degree = sum(index in (r.first, r.second) and r.kind != "relative_position"
                 for r in glyph.relationships)
    neighbors = [np.linalg.norm(s.center - stroke.center) / CELL
                 for s in glyph.strokes if s is not stroke]
    component_count = sum(s.component_path == stroke.component_path for s in glyph.strokes)
    neighbor = min(neighbors, default=1)
    return np.r_[relative.ravel(), stroke.center / CELL, length,
                 index / max(1, len(glyph.strokes) - 1), min(len(glyph.strokes), 20) / 8,
                 min(degree, 10) / 4, neighbor, min(len(stroke.component_path), 8) / 4,
                 component_count / len(glyph.strokes), ord(glyph.character) in range(0x30A0, 0x3100)]


def stroke_family(stroke):
    if stroke.kind:
        return stroke.kind
    points = arc_samples(stroke.cubics, 7)
    delta = points[-1] - points[0]
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    ratio = np.linalg.norm(delta) / max(length, .01)
    angle = np.arctan2(delta[1], delta[0])
    if length < 13:
        return "dot"
    if ratio < .52:
        return "loop"
    direction = int(np.floor((angle + np.pi / 8) / (np.pi / 4))) % 8
    return f"{'straight' if ratio > .88 else 'curve'}-{direction}"
