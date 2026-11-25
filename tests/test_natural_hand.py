"""Regression checks for ordered, reproducible natural writing."""

import unittest
from xml.etree import ElementTree

import numpy as np

from plotter.natural_hand.evaluate import cer, repeat_variation, structure
from plotter.natural_hand.generate import Writer
from plotter.natural_hand.render import raster, svg
from plotter.phase23.geometry import polyline


class TestNaturalHand(unittest.TestCase):
    def setUp(self):
        self.writer = Writer.__new__(Writer)
        paths = [polyline([[10, 20], [33, 43], [67, 29]], smooth=True)]
        self.writer.base = lambda *args: (paths, None, {}, "fixture")
        self.writer.model = {"global": np.eye(6).tolist()}

    def test_seeded_lines_and_order(self):
        text = "ひひひ\nカ4。"
        a = self.writer.make(text, "round", "statistical", seed=16)
        self.assertEqual(a, self.writer.make(text, "round", "statistical", seed=16))
        self.assertNotEqual(a, self.writer.make(text, "round", "statistical", seed=17))
        self.assertEqual([g["line"] for g in a["glyphs"]], [1, 1, 1, 2, 2, 2])
        self.assertEqual(structure(a)["max_cubic_seam"], 0)
        self.assertGreater(repeat_variation(a)[0]["average_point_variation"], 0)

    def test_zero_variation_matches_font_geometry(self):
        a = self.writer.make("春春春", method="hierarchy", amount=0.0)
        self.assertLess(repeat_variation(a)[0]["average_point_variation"], 0.00001)

    def test_vertical_line_order_and_render_exports(self):
        document = self.writer.make("あ\nア", "clear", "font", "vertical")
        first, second = [
            np.array(g["strokes"][0]["cubics"]) for g in document["glyphs"]
        ]
        self.assertGreater(first[..., 0].mean(), second[..., 0].mean())
        self.assertFalse(raster(document).getbbox() is None)
        self.assertIn(" C ", svg(document, centerlines=True))
        self.assertIn("polygon", svg(document))
        ElementTree.fromstring(svg(document, centerlines=True))

    def test_accented_punctuation_matching_is_optional(self):
        self.assertEqual(cer("4月、", "４月"), 1 / 3)
        self.assertEqual(cer("4月、", "４月", punctuation=False), 0)
