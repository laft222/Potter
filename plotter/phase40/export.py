"""Serialize timed motion and drawing artifacts independently."""

import json

from ..data import atomic_bytes
from ..natural_hand.render import png, svg
from .ink import raster


def compact(path, data):
    atomic_bytes(
        path,
        (
            json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            + "\n"
        ).encode(),
    )


def save(out, source, track, deposit, *, scale, name):
    png(raster(track, deposit, track["frame_units"], scale), out / f"{name}.png")
    compact(out / f"{name}.motion.json", track)
    compact(out / f"{name}.film.json", deposit)
    if source is not None:
        compact(out / f"{name}.json", source)
        atomic_bytes(out / f"{name}-center.svg", svg(source, centerlines=True).encode())
