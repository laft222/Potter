"""Generate reproducible Japanese handwriting with explicit ordered centerlines."""

import unicodedata
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from ..data import WriterFont, rendering_font
from ..geometry import arc_samples, glyph_transform
from ..phase2.data import estimate
from ..phase12.curves import warp_glyph, warp_stroke
from ..phase23.geometry import polyline
from ..phase24.model import StyleEngine, family
from ..phase25.common import MARKS
from ..phase25.marks import separate_marks
from ..phase30.corpus import Catalog
from ..phase34.teacher import calibrate
from ..phase35.model import component_groups
from ..raster import image_points
from .learn import band, neural

STYLES = {
    "clear": ("kleeone", "KleeOne-Regular.ttf", 0.20, 0.0, 1.0, 3.85, 0.58),
    "round": ("yomogi", "Yomogi-Regular.ttf", 1.5, 0.035, 1.07, 3.45, 0.44),
    "brisk": ("yuseimagic", "YuseiMagic-Regular.ttf", -0.45, -0.16, 0.94, 5.0, 0.82),
}
METHODS = ("standard", "prior", "font", "statistical", "hierarchy", "neural")

SYMBOLS = {
    "「": [[(71, 15), (35, 15), (35, 57)]],
    "」": [[(38, 94), (74, 94), (74, 52)]],
    "：": [[(49, 38), (51, 41)], [(49, 67), (51, 70)]],
    "？": [
        [(32, 31), (40, 23), (57, 22), (69, 31), (65, 44), (52, 52), (51, 61)],
        [(51, 77), (52, 79)],
    ],
    "…": [[(28, 57), (31, 58)], [(53, 57), (56, 58)], [(78, 57), (81, 58)]],
    "！": [[(53, 24), (54, 61)], [(54, 77), (55, 80)]],
}
PUNCT = set("。、・！？：…「」")
ALIASES = str.maketrans(
    {
        ":": "：",
        "?": "？",
        "!": "！",
        **{a: b for a, b in zip("０１２３４５６７８９", "0123456789", strict=True)},
    }
)


def kana_parts(char, glyph):
    plain = unicodedata.normalize("NFD", char)
    if glyph is None or len(plain) != 2 or plain[-1] not in MARKS:
        return None
    kind = MARKS[plain[-1]]
    count = len(glyph.strokes) - (2 if kind == "dakuten" else 1)
    return (plain[0], kind, count) if count >= 1 else None


def rect(paths):
    xy = np.concatenate([arc_samples(p, 28) for p in paths])
    return np.array([xy.min(0), xy.max(0)])


class Writer:
    def __init__(self, reference, assets, model, previous=None):
        self.ref = reference
        self.model = model
        self.previous = previous
        self.fonts = {}
        for style, (key, name, *_) in STYLES.items():
            config = SimpleNamespace(
                font=assets / f"{key}-{name}",
                writer_id=key,
                preset="local",
                writer_info={"license": "OFL-1.1"},
                font_em=100,
                baseline=92,
            )
            self.fonts[style] = WriterFont(config)
        self.glyph = lru_cache(maxsize=1500)(lambda ch: self.ref.read(ch))
        self.base = lru_cache(maxsize=1800)(self._base)

    def _base(self, ch, style, font):
        if ch in SYMBOLS:
            paths = [polyline(x, smooth=len(x) > 2 and ch == "？") for x in SYMBOLS[ch]]
            return paths, None, {}, "ordered-symbol"
        key = unicodedata.normalize("NFKC", ch)
        glyph = self.glyph(key)
        original = [s.cubics for s in glyph.strokes]
        if not font or ch in PUNCT:
            return original, glyph, {}, "KanjiVG"
        parts = kana_parts(ch, glyph)
        if parts:
            word, _, count = parts
            body, _, groups, source = self.base(word, style, font)
            if len(body) == count:
                return (
                    separate_marks([*body, *original[count:]], parts, original[count:]),
                    glyph,
                    groups,
                    source,
                )

        candidate = self.fonts[style]
        if not candidate.has(ch):
            candidate = self.fonts["clear"]
        if not candidate.has(ch):
            return original, glyph, {}, "fallback-KanjiVG"
        mask, clipped = candidate.mask(ch, 144)
        if clipped:
            return original, glyph, {}, "fallback-KanjiVG"
        if skeletonize(mask).sum() < 2:
            return original, glyph, {}, "fallback-KanjiVG"
        fit = estimate(glyph, mask)
        fitted = warp_glyph(glyph, fit["global"], fit["local"])
        anchors = image_points(skeletonize(mask))
        tree = cKDTree(anchors)
        p = np.concatenate([arc_samples(s, 25) for s in fitted])
        outside = float((tree.query(p)[0] > 5.1).mean())
        if outside > 0.24 or fit["confidence"] < 0.34:
            return original, glyph, {}, "fallback-KanjiVG"
        groups = component_groups(glyph)
        data = {
            i: (lineage[0][0] if lineage else None) for i, lineage in enumerate(groups)
        }
        return fitted, glyph, data, candidate.config.writer_id

    def make(
        self,
        text,
        style="clear",
        method="hierarchy",
        direction="horizontal",
        seed=3607,
        amount=1.0,
    ):
        if (
            style not in STYLES
            or method not in METHODS
            or direction not in ("horizontal", "vertical")
        ):
            raise ValueError("Unknown style, method or direction")
        if not np.isfinite(amount) or not 0 <= amount <= 1:
            raise ValueError("Variation must be in [0, 1]")
        lines = unicodedata.normalize("NFC", text).translate(ALIASES).splitlines()
        if not any(l.strip() for l in lines):
            raise ValueError("Provide at least one visible character")
        prior = None
        if method == "prior":
            if self.previous is None:
                raise ValueError("The preceding writer profile is required")
            repertoire = sorted(
                {
                    c
                    for line in lines
                    for c in line
                    if not c.isspace() and c not in PUNCT
                }
            )
            prior = StyleEngine(Catalog(self.ref.location, repertoire))
        rng = np.random.default_rng(seed)
        _, _, bend, slant, stretch, width, pen = STYLES[style]
        vertical = direction == "vertical"
        glyphs = []
        for row, line in enumerate(lines):
            cursor = 0.0
            drift = 0.0
            for ch in line:
                if ch.isspace():
                    cursor += 46
                    continue
                base, glyph, groups, origin = self.base(
                    ch, style, method not in {"standard", "prior"}
                )
                paths = base
                if prior is not None and ch not in PUNCT:
                    common = self.previous
                    profile = common["profiles"]["jawild_3"][common["base"]]
                    offset = common["aspect_offsets"]["jawild_3"]
                    paths, _ = prior.transform(
                        profile, ch, base, "mean", 1.0, guard=0.75
                    )
                    paths = calibrate(
                        paths,
                        offset.get(family(ch), offset["all"]),
                        common["strength"],
                        base,
                    )
                    origin = "previous-style-engine"
                if ch not in PUNCT and method in {"statistical", "hierarchy", "neural"}:
                    g = np.clip(
                        np.asarray(self.model["global"]) @ rng.normal(size=6), -8, 8
                    )
                    g[:2] = 0
                    g[4] += 109 * slant
                    g[2] += 109 * (stretch - 1)
                    paths = [glyph_transform(p, g * 0.38 * amount) for p in base]
                    if method in {"hierarchy", "neural"} and glyph:
                        component = {
                            key: np.clip(rng.normal(size=2) * 0.82, -1.55, 1.55)
                            for key in sorted(set(groups.values()) - {None})
                        }
                        paths = []
                        for i, (stroke, p) in enumerate(
                            zip(glyph.strokes, base, strict=True)
                        ):
                            if method == "neural":
                                effect = (
                                    np.clip(neural(stroke, self.model), -5, 5).reshape(
                                        6, 2
                                    )
                                    * 0.25
                                )
                            else:
                                factor = np.asarray(
                                    self.model["local"].get(
                                        str(band(stroke)), np.eye(12)
                                    )
                                )
                                effect = (
                                    np.clip(
                                        factor @ rng.normal(size=12), -4, 4
                                    ).reshape(6, 2)
                                    * 0.22
                                )
                            envelope = np.sin(np.linspace(0, np.pi, 6))[:, None]
                            matrix = effect * envelope
                            endpoints = arc_samples(p, 3)
                            axis_vector = endpoints[-1] - endpoints[0]
                            normal = (
                                axis_vector[::-1]
                                * [-1, 1]
                                / max(np.linalg.norm(axis_vector), 1)
                            )
                            matrix += envelope * normal * bend
                            matrix += (
                                component.get(groups.get(i), np.zeros(2))
                                * 0.47
                                * envelope
                            )
                            paths.append(
                                warp_stroke(p, g * 0.38 * amount, matrix * amount)
                            )
                parts = kana_parts(ch, glyph)
                if parts:
                    paths = separate_marks(paths, parts, base[parts[2] :])
                if ch == "。":
                    center = rect(paths).mean(0)
                    paths = [(p - center) * 0.67 + center for p in paths]
                bounds = rect(paths)
                sizes = np.ptp(bounds, axis=0)
                drift = 0.66 * drift + (
                    rng.normal() * 0.94 * amount
                    if method in {"statistical", "hierarchy", "neural"}
                    else 0
                )
                if ch in "0123456789":
                    advance = 58.0
                elif ch in PUNCT:
                    advance = 54.0 if not vertical else 92.0
                else:
                    advance = (
                        float(np.clip(sizes[0] + 16, 64, 105)) if not vertical else 96.0
                    )
                if ch == "ー" and vertical:
                    paths = [
                        (p - 54.5) @ np.array([[0, 1], [-1, 0]]) + 54.5 for p in paths
                    ]
                    bounds = rect(paths)
                if ch in "「」" and vertical:
                    paths = [
                        (p - 54.5) @ np.array([[0, 1], [-1, 0]]) + 54.5 for p in paths
                    ]
                    bounds = rect(paths)
                if vertical:
                    x = -row * 118.0 + 46 - bounds.mean(0)[0]
                    y = cursor + 49 - bounds.mean(0)[1] + drift
                    if ch in "。、":
                        x += 23
                        y -= 27
                else:
                    x = cursor + advance / 2 - bounds.mean(0)[0]
                    y = row * 124.0 + drift
                    if ch in "。、":
                        x = cursor + 12 - bounds.mean(0)[0]
                        y += 78 - bounds.mean(0)[1]
                weights = []
                for i, p in enumerate(paths):
                    steps = arc_samples(p, 24)
                    length = np.linalg.norm(np.diff(steps, axis=0), axis=1).sum()
                    spread = (
                        1.0
                        if method in {"standard", "font", "prior"}
                        else float(1 + rng.uniform(-0.14, 0.14) * amount)
                    )
                    # A rendering envelope over the centerline. These weights are designed, not observed pressure.
                    stroke_width = (
                        min(width, 2.75) if parts and i >= parts[2] else width
                    )
                    weights.append(
                        [
                            stroke_width * 0.76 * spread,
                            stroke_width * spread,
                            stroke_width * 0.96 * spread,
                            stroke_width * spread * (1 - pen * 0.52)
                            if length > 26
                            else stroke_width * 0.79 * spread,
                        ]
                    )
                glyphs.append(
                    {
                        "character": ch,
                        "line": row + 1,
                        "source": origin,
                        "advance": advance,
                        "strokes": [
                            {
                                "order": i + 1,
                                "id": glyph.strokes[i].id
                                if glyph
                                else f"symbol-{i + 1}",
                                "cubics": (p + [x, y]).round(5).tolist(),
                                "width": weights[i],
                            }
                            for i, p in enumerate(paths)
                        ],
                    }
                )
                cursor += advance
        return {
            "text": text,
            "style": style,
            "method": method,
            "direction": direction,
            "seed": seed,
            "stroke_order": "KanjiVG or explicit symbol template",
            "glyphs": glyphs,
        }


def outlines(text, writer, style="clear", vertical=False):
    """Original font raster control, kept separate from the ordered vector methods."""
    font = rendering_font(writer.fonts[style].config.font, 77)
    lines = text.splitlines()
    image = (
        Image.new(
            "RGB", (max(map(len, lines)) * 84 + 28, 124 * len(lines) + 20), "white"
        )
        if not vertical
        else Image.new(
            "RGB", (124 * len(lines) + 20, max(map(len, lines)) * 84 + 28), "white"
        )
    )
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        for j, c in enumerate(line):
            pos = (
                (18 + j * 83, 12 + i * 124)
                if not vertical
                else (12 + (len(lines) - i - 1) * 124, 18 + j * 83)
            )
            chosen = (
                font
                if c.isspace() or writer.fonts[style].has(c)
                else rendering_font(writer.fonts["clear"].config.font, 77)
            )
            draw.text(pos, c, font=chosen, fill="#17191f")
    return image
