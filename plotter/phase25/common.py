"""Shared character categories and geometry for document typography."""

import string
import unicodedata

import numpy as np

from ..geometry import arc_samples

MARKS = {"\u3099": "dakuten", "\u309a": "handakuten"}
SMALL = frozenset("ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ")
MARK_PUNCT = frozenset("、。！？!?・「」『』（）()：:＋+−-／/")
EXTRAS = string.ascii_letters + string.digits + "".join(sorted(MARK_PUNCT))
NORMALIZE = str.maketrans({chr(0xFF01 + i): chr(0x21 + i) for i in range(94)})


def clean(text):
    return (
        unicodedata.normalize("NFC", text)
        .translate(NORMALIZE)
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )


def category(character):
    if character in MARK_PUNCT:
        return "punct"
    if character in SMALL:
        return "small"
    if character in string.digits:
        return "digit"
    if character in string.ascii_letters:
        return "latin"
    if "ぁ" <= character <= "ゖ":
        return "hiragana"
    if "ァ" <= character <= "ヺ" or character == "ー":
        return "katakana"
    return "kanji"


def variant_of(character, glyphs):
    plain = unicodedata.normalize("NFD", character)
    if len(plain) != 2 or plain[-1] not in MARKS or plain[0] not in glyphs:
        return None
    count = len(glyphs[plain[0]].strokes)
    expected = 2 if MARKS[plain[-1]] == "dakuten" else 1
    if len(glyphs[character].strokes) != count + expected:
        return None
    return plain[0], MARKS[plain[-1]], count


def cloud(curves, samples=28):
    return np.concatenate([arc_samples(c, samples) for c in curves])


def bounds(points):
    return np.array([points.min(axis=0), points.max(axis=0)])
