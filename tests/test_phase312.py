import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from plotter.data import Reference
from plotter.designed_hand.model import Glyph, Part, parse
from plotter.geometry import arc_samples
from plotter.phase312.glyphs import Hand, Settings, shorten, weights
from plotter.phase312.page import Layout, bunsetsu, configuration, document


class ShapeTests(unittest.TestCase):
    def test_shortening_preserves_start_and_retains_a_proportional_bezier(self):
        raw = parse("M15 10 C18 27 31 29 55 40")[0]
        narrowed = shorten(raw[0], 0.82)[None]
        self.assertTrue(np.allclose(raw[0, 0], narrowed[0, 0]))
        self.assertGreater(float(np.linalg.norm(raw[-1, -1] - narrowed[-1, -1])), 0.5)
        direction = raw[0, 1] - raw[0, 0]
        np.testing.assert_allclose(narrowed[0, 1] - narrowed[0, 0], direction * 0.82)

    def test_independent_marks_and_outer_strokes_are_protected(self):
        upper = Part("丶", "top", parse("M41 14 Q44 16 47 20"), True)
        frame = Part("木", "", parse("M10 65 Q49 62 90 60 | M48 19 L46 87"), True)
        marks = weights(Glyph((upper, frame), "test"), Settings())
        self.assertTrue(all(mark.protected for mark in marks))

    def test_project_configuration_is_loaded(self):
        file = Path(__file__).resolve().parents[1] / "phase312.toml"
        options, layout, style, destination = configuration(file)
        self.assertGreater(options.contact_guard, 0)
        self.assertEqual((layout.parser, style), ("ginza", "fluent"))
        self.assertEqual(destination, Path("runs/phase3.12"))


class RenderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "data/kanjivg.zip"
        if not path.is_file():
            raise unittest.SkipTest("KanjiVG archive is unavailable")
        cls.reference = Reference(path)
        cls.addClassCleanup(cls.reference.close)
        cls.hand = Hand(cls.reference, "fluent", Settings())

    def test_wood_is_role_specific_and_baseline_is_stable(self):
        baseline = self.hand.base.glyph("林").parts
        self.assertEqual([p.role for p in baseline], ["left", "right"])
        result, edits, _ = self.hand.plan("林", "learned", True)
        self.assertEqual(edits, ("wood-left", "wood-right"))
        lengths = []
        for p in result.parts:
            curve = arc_samples(p.curves[-1], 31)
            lengths.append(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())
        self.assertLess(lengths[0], lengths[1] * 0.70)
        self.assertIs(self.hand.base.glyph("林").parts, baseline)
        self.assertEqual(self.hand.glyph("村").source, "learned components")

    def test_stroke_counts_and_kept_marks(self):
        neat = Hand(self.reference, "neat", Settings())
        quick = Hand(self.reference, "quick", Settings())
        self.assertEqual(len(neat.glyph("た", joined=False).curves), 4)
        self.assertEqual(len(quick.glyph("た").curves), 3)
        for hand in (neat, self.hand, quick):
            self.assertEqual(len(hand.glyph("河").parts[0].curves), 3)
            output = document(hand, "早い河の注記。", Layout(parser="off"))
            for g in output["glyphs"]:
                self.assertTrue(
                    all(s["protected"] for s in g["strokes"] if s["component"] == "丶")
                )
        self.assertEqual(output["variation"], 0)

    def test_parser_adds_only_boundary_spacing_and_keeps_local_geometry(self):
        text = "河まで行く"
        off = Layout(parser="off")
        plain = document(self.hand, text, off, uniform=True)
        with patch("plotter.phase312.page.bunsetsu", return_value=((0, 3), (3, 5))):
            spaced = document(
                self.hand, text, replace(off, parser="ginza"), uniform=True
            )
        for a, b in zip(plain["spacing"], spaced["spacing"], strict=True):
            expected = off.phrase_gap if b["boundary"] else 0
            self.assertAlmostEqual(
                b["optical_gap"] - a["optical_gap"], expected, places=3
            )
            self.assertGreaterEqual(b["bbox_gap"], 5.7)
        for a, b in zip(plain["glyphs"], spaced["glyphs"], strict=True):
            x = np.concatenate([np.asarray(s["cubics"]) for s in a["strokes"]])
            y = np.concatenate([np.asarray(s["cubics"]) for s in b["strokes"]])
            np.testing.assert_allclose(x - x[0, 0], y - y[0, 0], atol=0.00003)

    def test_zero_jitter_is_deterministic_in_vertical_and_horizontal(self):
        layout = Layout(parser="off")
        for direction in ("horizontal", "vertical"):
            args = (self.hand, "木を見ます。\n注記", layout)
            page = document(*args, direction=direction)
            self.assertEqual(page, document(*args, direction=direction))
            self.assertEqual(
                len(page["pen_sequences"]),
                sum(len(g["strokes"]) for g in page["glyphs"]),
            )


@unittest.skipUnless(
    find_spec("ja_ginza") and find_spec("ginza"), "GiNZA extra unavailable"
)
class GinzaTests(unittest.TestCase):
    def test_actual_bunsetsu_offsets_apply_to_original_text(self):
        text = "川のそばまで歩いていきます。"
        spans = bunsetsu(text, "ginza")
        self.assertGreater(len(spans), 1)
        self.assertEqual("".join(text[start:end] for start, end in spans), text)
