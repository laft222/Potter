import unittest
from itertools import pairwise
from pathlib import Path

import numpy as np

from plotter.data import Reference, stroke_cubics
from plotter.designed_hand.kana import BASIC, KANA, SMALL, VOICED
from plotter.designed_hand.kanji import CORE
from plotter.designed_hand.model import Hand, made_kanji
from plotter.designed_hand.page import document
from plotter.geometry import Glyph, Stroke


class ReferenceFixture:
    def has(self, char):
        return char == "休"

    def read(self, char):
        records = [
            ("left", "亻", ["M27 18 L10 60", "M24 43 L22 84"]),
            (
                "right",
                "木",
                ["M39 40 L85 35", "M60 15 L59 88", "M58 42 L40 69", "M62 44 L87 72"],
            ),
        ]
        strokes = tuple(
            Stroke(f"s{i}-{j}", None, (role,), stroke_cubics(spec))
            for i, (role, _, paths) in enumerate(records)
            for j, spec in enumerate(paths)
        )
        nodes = tuple(
            {"element": name, "component_id": role, "metadata": {"position": role}}
            for role, name, _ in records
        )
        return Glyph(char, strokes, nodes, {})


class AuthoredHandTests(unittest.TestCase):
    def test_exact_inventory_has_continuous_ordered_cubics(self):
        hand = Hand(ReferenceFixture())
        self.assertEqual(set(BASIC), set(KANA))
        self.assertEqual(len(BASIC), 46)
        self.assertEqual(len(set(CORE)), 50)
        for c in BASIC + "".join(VOICED) + "".join(SMALL) + CORE:
            glyph = hand.glyph(c)
            self.assertTrue(glyph.source.startswith("authored"), c)
            for stroke in glyph.curves:
                self.assertTrue(np.isfinite(stroke).all())
                np.testing.assert_array_equal(stroke[:-1, -1], stroke[1:, 0])

    def test_running_variants_replace_pen_lifts(self):
        hand = Hand(ReferenceFixture())
        for c in "きさり":
            self.assertEqual(
                len(hand.glyph(c, joined=False).curves) - 1,
                len(hand.glyph(c, joined=True).curves),
            )
        for c in "話海道":
            self.assertLess(
                len(made_kanji(c, True).curves), len(made_kanji(c, False).curves)
            )

    def test_exclusion_hides_the_whole_design_and_fit_rows(self):
        fit = Hand(ReferenceFixture(), excluded={"休"})
        self.assertNotIn("休", fit.train)
        self.assertEqual(fit.layout.count, 0)
        result = fit.glyph("休")
        self.assertEqual(result.source, "learned components")
        self.assertEqual([p.name for p in result.parts], ["亻", "木"])
        self.assertTrue(all(p.authored for p in result.parts))

    def test_pen_down_paths_cover_every_part_and_preserve_endpoints(self):
        hand = Hand(ReferenceFixture())
        data = document(hand, "ははへ。\nは へ", links=True)
        self.assertEqual(data, document(hand, "ははへ。\nは へ", links=True))
        flat = [(a, b) for sequence in data["pen_sequences"] for a, b in sequence]
        self.assertEqual(
            flat,
            [
                (i, j)
                for i, g in enumerate(data["glyphs"])
                for j in range(len(g["strokes"]))
            ],
        )
        long = [seq for seq in data["pen_sequences"] if len(seq) > 1]
        self.assertEqual(len(long), 1)
        for seq in long:
            paths = [data["glyphs"][i]["strokes"][j]["cubics"] for i, j in seq]
            for a, b in pairwise(paths):
                self.assertEqual(a[-1][-1], b[0][0])

    def test_real_unseen_examples_use_only_authored_parts(self):
        path = Path(__file__).resolve().parents[1] / "data/kanjivg.zip"
        if not path.is_file():
            self.skipTest("KanjiVG archive is unavailable")
        with Reference(path) as ref:
            hand = Hand(ref)
            text = "計記河江何付信晴湖送泉通造油問聞"
            self.assertTrue(all(c not in CORE for c in text))
            for c in text:
                g = hand.glyph(c)
                self.assertEqual(g.source, "learned components", c)
                self.assertTrue(all(p.authored for p in g.parts), c)
