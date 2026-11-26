"""Load additional Japanese captures, video-derived paths, and Latin pen data."""

import json
import string
from collections import defaultdict
from hashlib import sha256
from zipfile import ZipFile

import numpy as np

from ..data import atomic_bytes, digest, download
from .corpus import Sample, clean, read_lod

UJI_URL = (
    "https://archive.ics.uci.edu/static/public/177/uji+pen+characters+version+2.zip"
)
UJI_SHA = "0881b522911b99d9922820289441b50fd3d307f71cd7f9cc70e86872424a5f90"
ALPHANUMERIC = frozenset(string.ascii_letters + string.digits)
VIDEO_SOURCE = "Kanji alive reconstruction"


def lod_expansion(base, supplement):
    original = read_lod(base)
    existing = {r.sample_id for r in original}
    groups = defaultdict(list)
    for r in json.loads(supplement.read_text(encoding="utf-8")):
        if r["id"] in existing:
            raise ValueError(f"Duplicated public capture ID {r['id']}")
        existing.add(r["id"])
        groups[r["character"]].append(r)
    for char, rows in sorted(groups.items()):
        rows.sort(key=lambda r: sha256(r["id"].encode()).digest())
        for j, r in enumerate(rows):
            split = "train"
            if j == 0 and len(rows) >= 3:
                split = "test"
            elif j == 1 and len(rows) >= 5:
                split = "validation"
            original.append(
                Sample(
                    char,
                    None,
                    "StrokeLOD",
                    r["id"],
                    split,
                    tuple(map(clean, r["paths"])),
                )
            )
    return original


def video_records(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len({r["character"] for r in rows}) != len(rows):
        raise ValueError("Repeated Kanji alive character")
    return [
        Sample(
            r["character"],
            None,
            VIDEO_SOURCE,
            r["asset"],
            "reference",
            tuple(map(clean, r["paths"])),
        )
        for r in rows
    ]


def acquire_uji(root):
    path = root / "uji2.zip"
    if not path.is_file():
        atomic_bytes(path, download(UJI_URL, UJI_SHA, 16 * 1024**2))
    if digest(path) != UJI_SHA:
        raise ValueError("Unexpected UJI data hash")
    return path


def read_uji(path):
    with ZipFile(path) as archive:
        text = archive.read("ujipenchars2.txt").decode("latin-1")
    yield from parse_uji(text.splitlines())


def parse_uji(lines):
    lines = iter(s.strip() for s in lines)
    for line in lines:
        if not line.startswith("WORD "):
            continue
        _, char, tag = line.rsplit(maxsplit=2)
        writer = tag.rsplit("-", 1)[0]
        _, n = next(lines).split(maxsplit=1)
        paths = []
        for _ in range(int(n)):
            size, coordinates = next(lines).split("#", maxsplit=1)
            count = int(size.split()[1])
            if char in ALPHANUMERIC:
                p = np.fromstring(coordinates, sep=" ", dtype=float).reshape((-1, 2))
                if len(p) != count:
                    raise ValueError(f"Incorrect UJI point count for {char} {tag}")
                paths.append(clean(p))
        if paths:
            split = "train" if writer.startswith("trn_") else "test"
            yield Sample(char, writer, "UJI", f"{tag}/{char}", split, tuple(paths))
