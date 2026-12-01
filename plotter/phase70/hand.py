"""Compose independent Bézier motions with guards on the host character."""

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.spatial.distance import cdist

from ..designed_hand.kanji import CORE
from ..designed_hand.model import Glyph, Part, bounds, parse, transform
from ..geometry import arc_samples
from ..phase312.glyphs import Hand as Phase312
from .forms import COMPACT_FORMS, FORMS, GLYPHS
from .motions import MOTIONS, fit, new_motion
from .structure import components


@dataclass(frozen=True)
class Decision:
    component: str
    role: str
    method: str
    reason: str


def paths(curves):
    return np.array([arc_samples(c, 27) for c in curves])


def spacing(a, b):
    return float(cdist(a, b).min())


def changed_contact(before, after):
    return (before <= 1.7 and after > 4.0) or (before >= 5.0 and after < 1.25)


def guards(original, candidate, neighbors):
    before, after = paths(original), paths(candidate)
    for i in range(len(before)):
        # A labelled short mark needs its own visible trajectory.
        length = np.linalg.norm(np.diff(before[i], axis=0), axis=1).sum()
        revised = np.linalg.norm(np.diff(after[i], axis=0), axis=1).sum()
        if not 0.53 * length <= revised <= 1.70 * length:
            return "stroke-length"
        for j in range(i):
            if changed_contact(
                spacing(before[i], before[j]), spacing(after[i], after[j])
            ):
                return "internal-contact"
        for edge in neighbors:
            if changed_contact(spacing(before[i], edge), spacing(after[i], edge)):
                return "host-contact"
    return ""


def anchored_motion(original, candidate):
    """Reuse the authored turn and curvature in each stroke's endpoint frame."""
    out = []
    for a, b in zip(original, candidate, strict=True):
        start_a, end_a = a[0, 0], a[-1, -1]
        start_b, end_b = b[0, 0], b[-1, -1]
        u, v = end_b - start_b, end_a - start_a
        n = u @ u
        if n < 6 or v @ v < 6:
            out.append(a)
            continue
        scale = (u @ v) / n
        rotation = (u[0] * v[1] - u[1] * v[0]) / n
        mapped = (b - start_b) @ np.array(
            [[scale, rotation], [-rotation, scale]]
        ) + start_a
        if np.max(cdist(arc_samples(mapped, 33), arc_samples(a, 33)).min(axis=1)) > 7.0:
            mapped = a
        out.append(mapped)
    return tuple(out)


def plan_part(name, role, original, neighbors, method, *, authored=False):
    spec = COMPACT_FORMS.get((name, role, len(original))) if authored else None
    spec = spec or FORMS.get((name, role), FORMS.get((name, "")))
    if spec is None:
        return original, "retained", "no-role-example"
    template = parse(spec)
    box = bounds(original)
    if len(original) != len(template) or min(box[2:] - box[:2]) < 4:
        return original, "retained", "unsupported-stroke-map"
    direct = transform(template, box)
    if method == "dictionary":
        return direct, "role-template", ""
    reason = guards(original, direct, neighbors)
    if not reason:
        return direct, "role-template", ""
    adapted = anchored_motion(original, direct)
    if any(a is not b for a, b in zip(adapted, original, strict=True)) and not guards(
        original, adapted, neighbors
    ):
        return adapted, "anchored-motion", reason
    return original, "retained", reason


def structure_nodes(graph):
    return sorted(
        (n for n in graph if (n.name, n.role) in FORMS or (n.name, "") in FORMS),
        key=lambda n: (-len(n.indices), n.depth, n.indices[0]),
    )


class Hand:
    def __init__(
        self,
        reference,
        style,
        config,
        *,
        method="hierarchical",
        excluded=(),
        held_characters=(),
    ):
        self.reference = reference
        self.config = config
        self.baseline = Phase312(reference, style, config)
        self.method = method
        self.style = style
        self.excluded = frozenset(excluded)
        self.held_characters = frozenset(held_characters)
        self.plan = lru_cache(maxsize=4096)(self.make)

    @cached_property
    def motions(self):
        return fit(self.reference, self.baseline, self.held_characters)

    def glyph(self, char, mode="learned", joined=True):
        return self.plan(char, mode, joined)[0]

    def make(self, char, mode, joined):
        if mode == "reference" or self.style != "fluent":
            return self.baseline.glyph(char, mode, joined), ()
        form = GLYPHS.get(char if char not in "0123456789" else chr(ord(char) + 0xFEE0))
        if form:
            return Glyph((Part(char, "solo", parse(form), True),), "authored phase7"), (
                Decision(char, "solo", "authored", ""),
            )
        if char in CORE:
            glyph = self.baseline.glyph(char, mode, joined)
            output, decisions = [], []
            for i, part in enumerate(glyph.parts):
                role = (
                    "solo" if part.name == char and len(glyph.parts) == 1 else part.role
                )
                if part.name == "木" and not role:
                    role = "left" if bounds(part.curves)[0] < 38 else "right"
                if char == "想" and part.name == "木":
                    role = "nested"
                neighbors = [
                    p
                    for j, neighbor in enumerate(glyph.parts)
                    if i != j
                    for p in paths(neighbor.curves)
                ]
                if part.name in self.excluded:
                    curves, kind, reason = part.curves, "retained", "held-component"
                else:
                    curves, kind, reason = plan_part(
                        part.name,
                        role,
                        part.curves,
                        neighbors,
                        self.method,
                        authored=True,
                    )
                output.append(Part(part.name, part.role, curves, True))
                if kind != "retained" or reason != "no-role-example":
                    decisions.append(Decision(part.name, role, kind, reason))
            return Glyph(tuple(output), glyph.source, glyph.variant), tuple(decisions)
        if not self.reference.has(char) or not (
            "\u3400" <= char <= "\u9fff" or 0x20000 <= ord(char) <= 0x323AF
        ):
            return self.baseline.glyph(char, mode, joined), ()

        ref = self.reference.read(char)
        curves = tuple(stroke.cubics * (100 / 109) for stroke in ref.strokes)
        graph = components(ref, curves)
        sampled = list(paths(curves))
        masked = {i for n in graph if n.name in self.excluded for i in n.indices}
        output, selected, decisions = list(curves), {}, []
        for n in structure_nodes(graph):
            if n.name in self.excluded:
                decisions.append(Decision(n.name, n.role, "retained", "held-component"))
                continue
            if (
                n.fragment
                or not n.contiguous
                or any(i in selected or i in masked for i in n.indices)
            ):
                continue
            original = tuple(curves[i] for i in n.indices)
            neighbors = [p for i, p in enumerate(sampled) if i not in n.indices]
            changed, kind, reason = plan_part(
                n.name, n.role, original, neighbors, self.method
            )
            decisions.append(Decision(n.name, n.role, kind, reason))
            if kind != "retained":
                for i, curve in zip(n.indices, changed, strict=True):
                    output[i] = curve
                    selected[i] = n
                    sampled[i] = arc_samples(curve, 27)
        learned = {}
        if self.method == "hierarchical" and len(selected) < len(curves):
            medoids, _ = self.motions
            for i, stroke in enumerate(ref.strokes):
                motion = medoids.get(MOTIONS.get(stroke.kind))
                if i in selected or not motion:
                    continue
                if i in masked:
                    continue
                proposed = new_motion(curves[i], motion)
                if proposed is None or guards(
                    (curves[i],), (proposed,), sampled[:i] + sampled[i + 1 :]
                ):
                    continue
                output[i] = proposed
                sampled[i] = arc_samples(proposed, 27)
                learned[i] = motion.character
        parts = []
        i = 0
        while i < len(output):
            node = selected.get(i)
            if node is None:
                # Keep the label of the tightest named source node for review.
                label = min(
                    (n for n in graph if n.name and i in n.indices),
                    key=lambda n: (len(n.indices), -n.depth),
                    default=None,
                )
                parts.append(
                    Part(
                        label.name if label else "",
                        label.role if label else "",
                        (output[i],),
                        False,
                    )
                )
                if i in learned:
                    decisions.append(
                        Decision(
                            label.name if label else "",
                            label.role if label else "",
                            "learned-motion",
                            learned[i],
                        )
                    )
                i += 1
                continue
            hi = node.indices[-1] + 1
            parts.append(Part(node.name, node.role, tuple(output[i:hi]), True))
            i = hi
        source = (
            "role-conditioned"
            if len(selected) == len(curves)
            else (
                "role-conditioned + KanjiVG"
                if selected
                else ("learned motion + KanjiVG" if learned else "KanjiVG fallback")
            )
        )
        return Glyph(tuple(parts), source, "running" if joined else "separate"), tuple(
            decisions
        )
