"""Read ordered trajectories while retaining provenance and split membership."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tarfile import open as tar_open
from xml.etree import ElementTree

import numpy as np

from ..data import atomic_bytes, digest, download

TEGAKI = "7a74e442c4130cccc226a7e7c2b683ac94c0cccb"
TOMOE = "eb972ca751cc6c2dc6c7250a8ce29f08975876e4"
SOURCES = {
    "tegaki.tar.gz": (
        f"https://codeload.github.com/tegaki/tegaki/tar.gz/{TEGAKI}",
        "158b14b54d86da2b053b1872c99a436d2c0c7d342085cf1a4cd3a742eed0bc05",
        12 * 1024**2,
    ),
    "tomoe.tdic": (
        f"https://raw.githubusercontent.com/hiroyuki-komatsu/tomoe_data/{TOMOE}/all.tdic",
        "41d50c6ae4df24bac0c53f9ddc8a3d1eb96e436c4ab544b8c5b9b61dc267e8f4",
        2 * 1024**2,
    ),
}
WRITERS = {"native": "japanese-native1", "learner": "japanese-learner1"}
MEASURED = frozenset({"Tegaki", "StrokeLOD"})


@dataclass(eq=False, frozen=True, slots=True)
class Sample:
    character: str
    writer: str | None
    source: str
    sample_id: str
    split: str
    paths: tuple


def acquire(root):
    for name, (url, checksum, limit) in SOURCES.items():
        dest = root / name
        if not dest.is_file():
            atomic_bytes(dest, download(url, checksum, limit))
        if digest(dest) != checksum:
            raise ValueError(f"Unexpected source digest for {name}")


def clean(points):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not len(p) or not np.isfinite(p).all():
        raise ValueError("Expected finite nonempty XY coordinates")
    return p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]


def resample(points, count):
    p = clean(points)
    chord = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    t = np.linspace(0.0, chord[-1], count)
    return np.stack([np.interp(t, chord, a) for a in p.T], axis=1)


def normalize(paths):
    """Translate and uniformly scale a glyph into a unit writing cell."""
    p = np.concatenate(paths)
    low, high = p.min(0), p.max(0)
    center, width = (high + low) / 2.0, max(1.0, float(np.max(high - low)))
    return tuple((q - center) / width for q in paths)


def read_tegaki(path):
    """Take held-out sessions from their original data partitions."""
    records = []
    with tar_open(path, "r:gz") as archive:
        for member in archive:
            fields = member.name.split("/")
            if len(fields) != 7 or fields[1:3] != ["tegaki-lab", "data"]:
                continue
            phase, writer, session, filename = fields[3:]
            if writer not in WRITERS.values() or not filename.endswith(".xml"):
                continue
            with archive.extractfile(member) as stream:
                element = ElementTree.parse(stream).getroot()
            char = element.findtext("utf8")
            valid = (
                char is not None
                and len(char) == 1
                and int(Path(filename).stem) == ord(char)
            )
            if not valid:
                raise ValueError(f"Unexpected Tegaki label in {member.name}")
            strokes = tuple(
                clean([[point.attrib["x"], point.attrib["y"]] for point in stroke])
                for stroke in element.findall("./strokes/stroke")
            )
            if not strokes:
                raise ValueError(f"No stroke in {member.name}")
            split = (
                "test"
                if phase == "eval"
                else "validation"
                if session == "s4"
                else "train"
            )
            records.append(
                Sample(char, writer, "Tegaki", "/".join(fields[3:]), split, strokes)
            )
    return records


def lod_snapshot(raw):
    """Remove contributor metadata and keep only credited ordered coordinates."""
    output = []
    for row in raw:
        if row.get("license") != "https://creativecommons.org/licenses/by/4.0/":
            raise ValueError("StrokeLOD capture does not declare CC BY 4.0")
        strokes = sorted(row["strokes"], key=lambda s: s["order"])
        if [s["order"] for s in strokes] != list(range(1, len(strokes) + 1)):
            raise ValueError("Invalid stroke orders in StrokeLOD capture")
        paths = []
        for s in strokes:
            terms = s["path"].split()
            if (
                len(terms) % 3
                or terms[0] != "M"
                or any(op != "L" for op in terms[3::3])
            ):
                raise ValueError("Unsupported StrokeLOD path")
            paths.append(
                clean(list(zip(terms[1::3], terms[2::3], strict=True))).tolist()
            )
        output.append(
            {
                "id": row["@id"],
                "character": chr(int(row["character"].rsplit("+", 1)[1], 16)),
                "paths": paths,
            }
        )
    return output


def read_lod(path):
    groups = defaultdict(list)
    for row in json.loads(path.read_text(encoding="utf-8")):
        groups[row["character"]].append(row)
    records = []
    for char, rows in sorted(groups.items()):
        for i, row in enumerate(sorted(rows, key=lambda r: r["id"])):
            # No stable writer IDs are available. Never infer IDs from demographics.
            split = "test" if len(rows) >= 2 and i == len(rows) - 1 else "train"
            if len(rows) >= 4 and i == len(rows) - 2:
                split = "validation"
            records.append(
                Sample(
                    char,
                    None,
                    "StrokeLOD",
                    row["id"],
                    split,
                    tuple(map(clean, row["paths"])),
                )
            )
    return records


def read_tomoe(path):
    coords = re.compile(r"\((-?\d+)\s+(-?\d+)\)")
    for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
        char, count, *lines = block.strip().splitlines()
        if len(char) != 1:
            continue  # Editorial labels for historical variants are not Unicode glyph IDs.
        if int(count[1:]) != len(lines):
            raise ValueError(f"Unexpected Tomoe record {char}")
        strokes = tuple(clean(coords.findall(line)) for line in lines)
        if not strokes:
            continue
        yield Sample(char, None, "Tomoe", f"U+{ord(char):04X}", "template", strokes)


def load(source, lod):
    return [
        *read_tegaki(source / "tegaki.tar.gz"),
        *read_lod(lod),
        *read_tomoe(source / "tomoe.tdic"),
    ]
