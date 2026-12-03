"""Robust writer observations and topology-preserving personalization."""

from collections import defaultdict

import numpy as np

from ..phase24.model import family
from ..phase25.common import variant_of
from ..phase25.marks import component_signature, frames


def robust_rows(rows):
    """Limit outliers when the same glyph has repeat observations."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["character"]].append(row)
    result = []
    for group in groups.values():
        if len(group) < 3:
            result.extend(group)
            continue
        features = np.array([np.r_[r["global"], np.ravel(r["local"])] for r in group])
        deviation = np.sqrt(np.mean(np.square(features - np.median(features, axis=0)), axis=1))
        limit = max(2.0, 1.5 * float(np.median(deviation)))
        for row, error in zip(group, deviation, strict=True):
            result.append(row | {"confidence": row["confidence"] * min(1.0, limit / max(error, 1e-6))})
    return result


def mark_profiles(rows, glyphs):
    samples = defaultdict(list)
    for row in rows:
        char = row["character"]
        split = variant_of(char, glyphs)
        if split is None:
            continue
        _, kind, count = split
        ring = kind == "handakuten"
        reference = [part.cubics for part in glyphs[char].strokes]
        observed = row["image_curves"]
        body, height, marks = frames(observed, count)
        base, base_height, base_marks = frames(reference, count)
        actual = np.stack([component_signature(p, body[0], height, ring=ring) for p in marks])
        prior = np.stack([component_signature(p, base[0], base_height, ring=ring) for p in base_marks])
        delta = actual - prior
        if not ring:
            angle = np.arctan2(actual[:, 4], actual[:, 3]) / 2
            base_angle = np.arctan2(prior[:, 4], prior[:, 3]) / 2
            delta[:, 3] = (angle - base_angle + np.pi / 2) % np.pi - np.pi / 2
        samples[(family(char), kind)].append((char, delta))
    return samples


def mark_delta(profile, char, kind):
    if not profile:
        return None
    # Require repeat evidence from different donor characters in the same script.
    seen = [(c, values) for c, values in profile["marks"].get((family(char), kind), []) if c != char]
    distinct = {c for c, _ in seen}
    if len(distinct) < 2:
        return None
    per_char = [np.median([v for label, v in seen if label == c], axis=0) for c in sorted(distinct)]
    return np.median(per_char, axis=0) * len(distinct) / (len(distinct) + 3)
