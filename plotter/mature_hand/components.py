"""Share relative component widths or heights using one writer's spacing."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from ..observed_hand.corpus import normalize
from ..observed_hand.parts import groups


def placement(paths, labelled):
    if len(labelled) != 2 or sum(len(ids) for _, ids in labelled) != len(paths):
        return None
    boxes = []
    for tag, ids in labelled:
        points = np.concatenate([paths[i] for i in ids])
        boxes.append((tag, ids, points.min(0), points.max(0)))
    axis = int(
        np.argmax(np.abs((boxes[0][2] + boxes[0][3]) - (boxes[1][2] + boxes[1][3])))
    )
    first, second = sorted(boxes, key=lambda row: (row[2][axis] + row[3][axis]) / 2)
    a, b = first[3][axis] - first[2][axis], second[3][axis] - second[2][axis]
    gap = second[2][axis] - first[3][axis]
    if min(a, b) < 0.13 or gap < 0.035:
        return None
    return first, second, axis, float(a / (a + b)), float(gap)


class ComponentSpacing:
    def __init__(self, reference, recorded):
        self.reference = reference
        self.tags = lru_cache(maxsize=512)(self.lookup)
        pools = defaultdict(list)
        for sample in recorded:
            tag = self.tags(sample.character)
            if tag is None or tag[0] != len(sample.paths):
                continue
            found = placement(normalize(sample.paths), tag[1])
            if found is None:
                continue
            a, b, axis, fraction, gap = found
            for side, part in enumerate((a, b)):
                share = fraction if side == 0 else 1 - fraction
                pools[axis, side, part[0]].append((share, gap))
        self.targets = {
            k: tuple(np.median(rows, axis=0))
            for k, rows in pools.items()
            if len(rows) >= 4
        }

    def lookup(self, char):
        if not self.reference.has(char):
            return None
        glyph = self.reference.read(char)
        return len(glyph.strokes), groups(glyph)

    def apply(self, char, paths):
        labelled = self.tags(char)
        if labelled is None or len(paths) != labelled[0]:
            return paths, False
        found = placement(paths, labelled[1])
        if found is None:
            return paths, False
        a, b, axis, initial, initial_gap = found
        pairs = [
            (self.targets.get((axis, i, group[0])), i) for i, group in enumerate((a, b))
        ]
        samples = [
            (target[0] if i == 0 else 1 - target[0], target[1])
            for target, i in pairs
            if target is not None
        ]
        if not samples:
            return paths, False
        share, gap = np.median(samples, axis=0)
        if abs(initial - share) > 0.20:
            return paths, False
        # Preserve the outer frame, use uniform per-component scaling, and keep its guide axis.
        left, right = a[2][axis], b[3][axis]
        g = max(
            0.034,
            initial_gap + float(np.clip((gap - initial_gap) * 0.17, -0.008, 0.008)),
        )
        split = initial + float(np.clip((share - initial) * 0.22, -0.024, 0.024))
        widths = ((right - left - g) * split, (right - left - g) * (1 - split))
        output = list(paths)
        for group, size, sign, edge in zip(
            (a, b), widths, (1.0, -1.0), (left, right), strict=True
        ):
            _, indexes, lo, hi = group
            scale = size / (hi[axis] - lo[axis])
            if not 0.94 <= scale <= 1.06:
                return paths, False
            center = (hi + lo) / 2
            target = center.copy()
            target[axis] = edge + sign * size / 2
            for i in indexes:
                output[i] = (paths[i] - center) * scale + target
        return tuple(output), bool(abs(g - initial_gap) + abs(split - initial) > 0.001)
