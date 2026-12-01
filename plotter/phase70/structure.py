"""KanjiVG hierarchy with explicit stroke membership and component roles."""

from collections import Counter
from dataclasses import dataclass

from ..designed_hand.model import bounds

ALIASES = {"辶": "⻌", "⻍": "⻌", "⺾": "艹", "⺅": "亻", "⺖": "忄"}
POSITION = {
    "left": "左右",
    "right": "左右",
    "top": "上下",
    "bottom": "上下",
    "nyo": "繞",
    "nyoc": "繞",
    "tare": "垂",
    "tarec": "垂",
    "kamae": "構",
    "kamaec": "構",
}


@dataclass(frozen=True)
class Component:
    id: str
    parent: str | None
    name: str
    role: str
    indices: tuple[int, ...]
    depth: int
    fragment: bool

    @property
    def contiguous(self):
        return self.indices == tuple(range(self.indices[0], self.indices[-1] + 1))


def components(reference, curves):
    positions = {}
    membership = {}
    for index, stroke in enumerate(reference.strokes):
        for depth, node in enumerate(stroke.component_path):
            membership.setdefault(node, []).append(index)
            positions[node] = depth
    nodes = [n for n in reference.components if n["component_id"] in membership]
    counts = Counter(
        (n["parent_id"], n["element"]) for n in nodes if n["metadata"].get("part")
    )
    whole = bounds(curves)
    result = []
    for n in nodes:
        key = n["component_id"]
        name = n["element"] or ""
        metadata = n["metadata"]
        parent, indices = n["parent_id"], tuple(membership[key])
        role = metadata.get("position", "")
        name = ALIASES.get(name, name)
        if name == "木" and reference.character == "森" and not role:
            part = bounds(tuple(curves[i] for i in indices))
            role = "left" if part[0] + part[2] < whole[0] + whole[2] else "right"
        if name == "木" and role == "left" and positions[key] > 1:
            role = "nested"
        if not role and len(indices) == len(curves):
            role = "solo"
        fragmented = counts[parent, n["element"]] > 1 or bool(metadata.get("partial"))
        result.append(
            Component(key, parent, name, role, indices, positions[key], fragmented)
        )
    return tuple(result)


def categories(reference, nodes):
    radical = next(
        (
            n["element"]
            for n in reference.components
            if n["radical"] in {"general", "tradit"} and n["element"]
        ),
        "",
    )
    roles = {POSITION[n.role] for n in nodes if n.role in POSITION and n.depth <= 1}
    return radical or "未注記", "・".join(sorted(roles)) or "単独・未注記"
