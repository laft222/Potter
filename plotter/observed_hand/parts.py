"""Recompose unfamiliar characters using complete pen-written components."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..geometry import arc_samples
from ..phase35.model import component_groups
from .corpus import normalize, resample


@dataclass(slots=True)
class Part:
    character: str
    writer: str
    sample: str
    paths: tuple
    descriptor: np.ndarray


def groups(glyph):
    buckets = defaultdict(list)
    for i, lineage in enumerate(component_groups(glyph)):
        if lineage:
            key, tag = lineage[0]
            buckets[key, tag].append(i)
    return [
        (tag, tuple(ids))
        for (_, tag), ids in buckets.items()
        if 1 < len(ids) < len(glyph.strokes)
    ]


def localize(paths):
    cloud = np.concatenate(paths)
    lo, hi = cloud.min(0), cloud.max(0)
    center, span = (hi + lo) / 2, max(0.025, float((hi - lo).max()))
    return tuple((p - center) / span for p in paths), center, span


def signature(paths):
    return np.concatenate([resample(p, 7).ravel() for p in paths])


class Components:
    def __init__(self, reference, records):
        self.reference = reference
        self.templates = lru_cache(maxsize=512)(self.raw)
        self.bank = defaultdict(list)
        for s in records:
            if s.source != "Tegaki" or s.split != "train":
                continue
            template = self.templates(s.character)
            if template is None:
                continue
            paths, tagged = template
            if len(paths) != len(s.paths):
                continue
            real = normalize(s.paths)
            for tag, ids in tagged:
                actual, _, _ = localize([real[i] for i in ids])
                structure, _, _ = localize([paths[i] for i in ids])
                measured = signature(actual)
                if np.mean(np.abs(measured - signature(structure))) <= 0.23:
                    self.bank[tag, len(ids)].append(
                        Part(s.character, s.writer, s.sample_id, actual, measured)
                    )

    def raw(self, character):
        if not self.reference.has(character):
            return None
        glyph = self.reference.read(character)
        ref = normalize([arc_samples(s.cubics, 22) for s in glyph.strokes])
        return ref, groups(glyph)

    def compose(self, character, writer):
        template = self.templates(character)
        if not template:
            return None, {}
        reference, labels = template
        paths = list(reference)
        donors = {}
        for tag, indexes in labels:
            options = [
                p
                for p in self.bank[tag, len(indexes)]
                if p.character != character and p.writer == writer
            ]
            if not options:
                continue
            target, center, scale = localize([reference[i] for i in indexes])
            expected = signature(target)
            selected = min(
                options,
                key=lambda opt: float(np.mean(np.abs(opt.descriptor - expected))),
            )
            if float(np.mean(np.abs(selected.descriptor - expected))) > 0.18:
                continue
            for i, p in zip(indexes, selected.paths, strict=True):
                paths[i] = p * scale + center
                donors[i] = selected.sample
        return tuple(paths) if donors else None, donors
