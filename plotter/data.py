"""Data acquisition, source provenance, writing-cell normalization, and data splits."""

import json
import os
import random
import re
import tempfile
import tomllib
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from svgpathtools import CubicBezier, Line, QuadraticBezier, parse_path

from .geometry import CELL, Glyph, Stroke, xy

KVG_COMMIT = "d95a97627fd9fe5b2c8d06ca81e38149609c0c1e"
KVG_URL = f"https://codeload.github.com/KanjiVG/kanjivg/zip/{KVG_COMMIT}"
KVG_HASH = "a8b4a8949f72557be932c9be8012f18e11fa420f90d85585c8ab283e17152348"
KVG_LICENSE = "CC-BY-SA-3.0"
KVG_LICENSE_URL = "https://creativecommons.org/licenses/by-sa/3.0/"
TANUKI_URL = "https://tanukifont.com/download/TanukiMagic_1_22.zip"
TANUKI_HASH = "67f9ef68b043c036dc8c64cc70c266b9547853978fcf209050a8221c91766e1f"
TANUKI_FONT_HASH = "e4a1be7078036ba7482b1102e0a720f4e2848716f6a4862607a2c69d44d43278"
TANUKI_TERMS = "https://tanukifont.com/fonts-user-policy/tanukimagic-readme-txt/"
YUSEI_ROOT = "https://raw.githubusercontent.com/google/fonts/f8b1f3f6690a9866048f0c0617decb620ab4b6ca/ofl/yuseimagic"
YUSEI_HASH = "82098615f39ed9da6a8ccc674b9006e49c70dd5b775a7a1697f6bedd22ce25a2"
YUSEI_OFL_HASH = "c74e8c47951ddd9c902f07097761cfa0457993e28d8e1e946e273c0250be77c9"
KANA = "".join(chr(n) for n in range(0x3041, 0x3100)
               if unicodedata.category(chr(n)) in {"Lo", "Lm"})


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, content):
    raw = json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    atomic_bytes(path, raw.encode())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def download(url, digest_expected, limit):
    with urlopen(url, timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit or sha256(data).hexdigest() != digest_expected:
        raise ValueError(f"Download checksum or size validation failed: {url}")
    return data


def fetch(reference, font=None, preset="tanuki"):
    from io import BytesIO

    reference = Path(reference)
    if not reference.exists():
        if reference.suffix.lower() != ".zip":
            raise ValueError("For automatic acquisition, reference.path must end in .zip")
        atomic_bytes(reference, download(KVG_URL, KVG_HASH, 45 * 1024**2))
    if reference.is_file() and digest(reference) == KVG_HASH:
        with ZipFile(reference) as archive:
            notice = archive.read(f"kanjivg-{KVG_COMMIT}/COPYING")
        atomic_bytes(reference.with_name(reference.stem + "-COPYING.txt"), notice)
    if font is None or preset == "local":
        return
    font = Path(font)
    if preset == "tanuki":
        if font.exists() and digest(font) != TANUKI_FONT_HASH:
            raise ValueError("Existing font differs from the tanuki preset. Use writer.preset = 'local'.")
        notice_path = font.with_name(font.stem + "-readme.txt")
        if not font.exists() or not notice_path.exists():
            data = download(TANUKI_URL, TANUKI_HASH, 12 * 1024**2)
            with ZipFile(BytesIO(data)) as archive:
                atomic_bytes(font, archive.read("TanukiMagic.ttf"))
                atomic_bytes(notice_path, archive.read("readme.txt"))
    elif preset == "yusei":
        if font.exists() and digest(font) != YUSEI_HASH:
            raise ValueError("Existing font differs from the yusei preset. Use writer.preset = 'local'.")
        if not font.exists():
            atomic_bytes(font, download(f"{YUSEI_ROOT}/YuseiMagic-Regular.ttf", YUSEI_HASH, 9 * 1024**2))
        atomic_bytes(font.with_name(font.stem + "-OFL.txt"),
                     download(f"{YUSEI_ROOT}/OFL.txt", YUSEI_OFL_HASH, 25 * 1024))


@dataclass(frozen=True)
class Config:
    reference: Path
    font: Path | None
    preset: str
    writer_id: str
    writer_info: dict
    output: Path
    characters: str
    holdout: str
    holdout_fraction: float
    seed: int
    resolution: int
    fit_iterations: int
    min_confidence: float
    font_em: float
    baseline: float
    variants: int
    variation_strength: float
    jobs: int


def config_from(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        cfg = tomllib.load(stream)
    reference = cfg.get("reference", {})
    writer = cfg.get("writer", {})
    training = cfg.get("training", {})
    generation = cfg.get("generation", {})
    output = cfg.get("output", {})
    preset = writer.get("preset", "tanuki")
    if preset not in {"tanuki", "yusei", "local"}:
        raise ValueError("writer.preset must be tanuki, yusei, or local")
    default_font = {"tanuki": "data/TanukiMagic.ttf", "yusei": "data/YuseiMagic-Regular.ttf", "local": None}
    font = writer.get("path", default_font[preset])
    result = Config(
        reference=path.parent / reference.get("path", "data/kanjivg.zip"),
        font=path.parent / font if font else None,
        preset=preset,
        writer_id=writer.get("id", "tanukizamurai" if preset != "local" else "local-writer"),
        writer_info={key: writer[key] for key in ("origin", "source", "license", "license_url") if key in writer},
        output=path.parent / output.get("path", "runs/phase1"),
        characters=training.get("characters", "kana"),
        holdout=training.get("holdout", ""),
        holdout_fraction=float(training.get("holdout_fraction", .22)),
        seed=int(training.get("seed", 2026)),
        resolution=int(training.get("resolution", 160)),
        fit_iterations=int(training.get("fit_iterations", 16)),
        min_confidence=float(training.get("min_confidence", .28)),
        font_em=float(writer.get("em", 100)),
        baseline=float(writer.get("baseline", 92)),
        variants=int(generation.get("variants", 4)),
        variation_strength=float(generation.get("strength", .65)),
        jobs=int(training.get("jobs", 1)),
    )
    if not 0 < result.holdout_fraction < 1 or not 0 <= result.min_confidence <= 1:
        raise ValueError("Invalid holdout_fraction or min_confidence")
    if not 96 <= result.resolution <= 512 or not 4 <= result.fit_iterations <= 100 or result.jobs < 1:
        raise ValueError("resolution must be 96–512, fit_iterations 4–100, and jobs positive")
    if not 1 <= result.variants <= 64 or not 0 <= result.variation_strength <= 2 or result.seed < 0:
        raise ValueError("Invalid variant count, variation strength, or seed")
    if not 30 <= result.font_em <= 145 or not 30 <= result.baseline <= 125 or not result.writer_id:
        raise ValueError("Invalid writer em, baseline, or id")
    return result


def glyph_code(character):
    return f"U+{ord(character):04X}"


def characters(text):
    return tuple(dict.fromkeys(c for c in character_sequence(text)))


def character_sequence(text):
    return [c for c in unicodedata.normalize("NFC", text) if not c.isspace()]


def kana_family(character):
    small = dict(zip("ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ", "あいうえおつやゆよわかけアイウエオツヤユヨワカケ"))
    root = unicodedata.normalize("NFD", character)[0]
    return small.get(root, root)


def split_characters(eligible, explicit, fraction, seed, cmap):
    # All Unicode variants of a kana family and cmap aliases belong to the same split.
    groups = {}
    cmap_group = {}
    for character in eligible:
        family = kana_family(character)
        glyph_name = cmap[ord(character)]
        previous = cmap_group.setdefault(glyph_name, family)
        if family not in groups:
            groups[family] = {family}
        if previous not in groups:
            groups[previous] = {previous}
        merged = groups[family] | groups[previous]
        for member in merged:
            groups[member] = merged
    if explicit:
        missing = set(explicit).difference(eligible)
        if missing:
            raise ValueError(f"Requested holdouts have no usable pair: {''.join(sorted(missing))}")
        held_families = set().union(*(groups[kana_family(c)] for c in explicit))
    else:
        unique = sorted({tuple(sorted(group)) for group in groups.values()})
        random.Random(seed).shuffle(unique)
        count = max(1, min(len(unique)-1, round(len(unique) * fraction)))
        held_families = set().union(*unique[:count])
    train = tuple(c for c in eligible if kana_family(c) not in held_families)
    test = tuple(c for c in eligible if kana_family(c) in held_families)
    if len(train) < 4 or not test:
        raise ValueError("Use at least four training glyphs and one distinct holdout")
    return train, test


def local_name(name):
    return name.rsplit("}", 1)[-1]


def stroke_cubics(path_data):
    path = parse_path(path_data)
    if not len(path) or not path.iscontinuous():
        raise ValueError("A pen-contact stroke must contain one continuous path")
    converted = []
    for segment in path:
        if isinstance(segment, Line):
            start, end = segment.start, segment.end
            points = start, start + (end-start)/3, start + 2*(end-start)/3, end
        elif isinstance(segment, QuadraticBezier):
            start, control, end = segment.start, segment.control, segment.end
            points = start, start + 2*(control-start)/3, end + 2*(control-end)/3, end
        elif isinstance(segment, CubicBezier):
            points = segment.bpoints()
        else:
            raise ValueError(f"Unsupported reference segment: {type(segment).__name__}")
        converted.append([xy(p) for p in points])
    return np.array(converted)


def parse_glyph(source, character, provenance):
    root = ET.fromstring(source)
    view_box = np.array(root.get("viewBox", "0 0 109 109").replace(",", " ").split(), dtype=float)
    if view_box.shape != (4,) or np.any(view_box[2:] <= 0):
        raise ValueError("Invalid SVG viewBox")
    group = next((node for node in root.iter() if node.get("id", "").startswith("kvg:StrokePaths_")), None)
    if group is None:
        raise ValueError(f"Missing KanjiVG StrokePaths for {character}")
    components, strokes = [], []

    def walk(node, ancestry):
        tag = local_name(node.tag)
        attr = {local_name(key): value for key, value in node.attrib.items()}
        if "transform" in attr:
            raise ValueError("SVG transformations within StrokePaths are unsupported")
        if tag == "path":
            stroke_id = attr["id"]
            curves = (stroke_cubics(attr["d"]) - view_box[:2]) * CELL / view_box[2:]
            strokes.append(Stroke(stroke_id, attr.get("type"), ancestry, curves))
            return
        if tag == "g" and node is not group:
            component_id = attr.get("id", f"component-{len(components)+1}")
            ancestry = (*ancestry, component_id)
            components.append({
                "component_id": component_id, "parent_id": ancestry[-2] if len(ancestry) > 1 else None,
                "element": attr.get("element"), "radical": attr.get("radical"),
                "metadata": {key: value for key, value in attr.items()
                             if key not in {"id", "element", "radical"}},
            })
        for child in node:
            walk(child, ancestry)

    walk(group, ())
    if not strokes or len({s.id for s in strokes}) != len(strokes):
        raise ValueError(f"Missing or duplicate stroke ids for {character}")
    orders = [re.search(r"-s(\d+)$", stroke.id) for stroke in strokes]
    if all(orders):
        indices = [int(match[1]) for match in orders]
        if sorted(indices) != list(range(1, len(strokes) + 1)):
            raise ValueError(f"Malformed stroke order for {character}")
        strokes = [stroke for _, stroke in sorted(zip(indices, strokes))]
    return Glyph(character, tuple(strokes), tuple(components), provenance)


class Reference:
    def __init__(self, location):
        self.location = Path(location)
        self.archive = None
        if not self.location.exists():
            raise ValueError(f"Reference missing: {location}. Run fetch or specify a local KanjiVG path.")
        if self.location.is_dir() and (self.location / "kanji").is_dir():
            self.location /= "kanji"
        self.source = {"name": "KanjiVG", "attribution": "Ulrich Apel and contributors",
                       "source": "https://kanjivg.tagaini.net/", "license": KVG_LICENSE,
                       "license_url": KVG_LICENSE_URL}
        if self.location.is_file():
            self.archive = ZipFile(self.location)
            checksum = digest(self.location)
            self.source["archive_sha256"] = checksum
            if checksum == KVG_HASH:
                self.source["revision"] = KVG_COMMIT
                self.source["download"] = KVG_URL
            self.files = {Path(name).name: name for name in self.archive.namelist()
                          if re.fullmatch("[0-9a-f]{5,6}\\.svg", Path(name).name)}
        else:
            self.files = {path.name: path for path in self.location.glob("*.svg")
                          if re.fullmatch("[0-9a-f]{5,6}\\.svg", path.name)}
        if not self.files:
            self.close()
            raise ValueError(f"No KanjiVG SVGs found in {location}")

    def close(self):
        if self.archive:
            self.archive.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        self.close()

    def has(self, character):
        return f"{ord(character):05x}.svg" in self.files

    def read(self, character):
        filename = f"{ord(character):05x}.svg"
        if filename not in self.files:
            raise ValueError(f"No KanjiVG stroke in this reference for {character} ({glyph_code(character)})")
        entry = self.files[filename]
        data = self.archive.read(entry) if self.archive else entry.read_bytes()
        source = {**self.source, "file": filename, "glyph_sha256": sha256(data).hexdigest()}
        return parse_glyph(data, character, source)


@lru_cache(maxsize=8)
def rendering_font(path, size):
    return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.BASIC)


class WriterFont:
    def __init__(self, config):
        if not config.font or not config.font.is_file():
            raise ValueError("Writer font missing. Run fetch or configure writer.path for a local TTF/OTF.")
        self.config = config
        self.checksum = digest(config.font)
        with TTFont(config.font, lazy=True) as font:
            unicode_cmap = font.getBestCmap() or {}
            self.cmap = {code: name for code, name in unicode_cmap.items() if name != ".notdef"}
            self.empty_codes = set()
            if "loca" in font:
                offsets = font["loca"].locations
                for code, glyph_name in self.cmap.items():
                    index = font.getGlyphID(glyph_name)
                    if offsets[index] == offsets[index+1]:
                        self.empty_codes.add(code)
            name = font["name"].getDebugName(1) or config.font.name
            self.units_per_em = font["head"].unitsPerEm
        if not self.cmap:
            raise ValueError("Writer font has no Unicode cmap")
        self.provenance = self.make_provenance(name)

    def make_provenance(self, name):
        cfg = self.config
        data = {"name": name, "writer_id": cfg.writer_id, "sha256": self.checksum,
                "units_per_em": self.units_per_em, "preset": cfg.preset}
        if cfg.preset == "tanuki":
            if self.checksum != TANUKI_FONT_HASH:
                raise ValueError("Font checksum does not match Tanuki Permanent Marker 1.22")
            data.update({"origin": "Scanned paper handwriting in permanent marker; font credited to Tanukizamurai",
                         "source": TANUKI_URL, "license": "Tanuki Permanent Marker 1.22 terms", "license_url": TANUKI_TERMS})
        elif cfg.preset == "yusei":
            if self.checksum != YUSEI_HASH:
                raise ValueError("Font checksum does not match the pinned Yusei Magic")
            data.update({"origin": "Redrawn from Tanuki Permanent Marker, whose source is scanned handwriting",
                         "source": "https://github.com/tanukifont/YuseiMagic", "license": "OFL-1.1",
                         "license_url": "https://openfontlicense.org/open-font-license-official-text/"})
        else:
            data.update({"origin": "User-supplied, provenance unverified", "license": "Unspecified"})
            data.update(cfg.writer_info)
        return data

    def has(self, character):
        return ord(character) in self.cmap and ord(character) not in self.empty_codes

    def mask(self, character, resolution):
        if not self.has(character):
            raise ValueError(f"Writer font has no glyph for {character} ({glyph_code(character)})")
        config = self.config
        scale = resolution * 3 / CELL
        font = rendering_font(config.font, round(config.font_em * scale))
        width = resolution * 3
        pad = width
        image = Image.new("L", (width + 2*pad, width + 2*pad))
        drawer = ImageDraw.Draw(image)
        x = image.width / 2 - font.getlength(character) / 2
        y = pad + scale * config.baseline
        drawer.text((x, y), character, fill=255, font=font, anchor="ls")
        bounds = image.point(lambda x: 255 if x >= 128 else 0).getbbox()
        clipped = bounds is not None and (min(bounds[:2]) < pad or max(bounds[2:]) > pad + width)
        cell = image.crop((pad, pad, pad + width, pad + width))
        mask = np.asarray(cell.resize((resolution, resolution), Image.Resampling.LANCZOS)) >= 128
        if not np.any(mask):
            raise ValueError(f"Writer glyph is empty in the configured writing cell: {character}")
        return mask, clipped
