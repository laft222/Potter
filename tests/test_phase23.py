import unittest
from pathlib import Path

import numpy as np

from plotter.geometry import evaluate
from plotter.phase12.benchmark import group_for
from plotter.phase23.data import QUERY, StudyData, script
from plotter.phase23.geometry import decode, polyline, score


class Phase23Tests(unittest.TestCase):
    def test_absolute_positions_pen_lifts_and_eos(self):
        expected = [polyline([[10, 10], [30, 10]]), polyline([[30, 30], [30, 50]])]
        raw = [
            [1, 1, 1, 0, 0],
            [2, 0, 0, 1, 0],
            [0, 2, 1, 0, 0],
            [0, 2, 0, 1, 0],
            [70, 70, 0, 0, 1],
            [70, 70, 1, 0, 0],
        ]
        curves, info = decode(raw, expected)
        self.assertTrue(info["eos"])
        self.assertEqual(info["pen_contact_points"], 4)
        for a, b in zip(curves, expected, strict=True):
            np.testing.assert_allclose(a, b)
        with self.assertRaises(ValueError):
            decode([[0, 0, 1, 1, 0]], expected)

    def test_polyline_cubics_are_exact_and_non_degenerate(self):
        points = [[2, 4], [6, 8], [8, 8]]
        curve = polyline(points)
        np.testing.assert_allclose(
            evaluate(curve, np.array([0, 0.25, 0.5, 0.75, 1])),
            [[2, 4], [4, 6], [6, 8], [7, 8], [8, 8]],
        )
        self.assertEqual(polyline([[2, 4]]).shape, (1, 4, 2))

    def test_unequal_count_and_order_get_separate_scores(self):
        a = [polyline([[10, 10], [30, 10]]), polyline([[20, 0], [20, 20]])]
        reordered = score(a[::-1], a)
        self.assertAlmostEqual(reordered["glyph_chamfer"], 0)
        self.assertIsNone(reordered["ordered_stroke_frechet"])
        self.assertEqual(reordered["stroke_order_agreement"], 0)
        self.assertEqual(score(a[:1], a)["unpaired_strokes"], 1)
        self.assertEqual(score([], a)["missing_output"], 1)

    def test_nested_training_never_uses_query_character_or_kana_family(self):
        root = Path(__file__).resolve().parents[1]
        if not (root / "runs/phase2/teachers/klee/train.json.gz").is_file():
            self.skipTest("Saved Phase 2 experimental data unavailable")
        prepared = StudyData(root / "phase21.toml", 22326)
        prohibited = {group_for(c) for c in QUERY if script(c) != "kanji"}
        for entry in prepared.writers.values():
            support = entry["support"]
            self.assertEqual(len(set(support)), 100)
            self.assertTrue(set(support).isdisjoint(QUERY))
            self.assertTrue(
                prohibited.isdisjoint(
                    group_for(c) for c in support if script(c) != "kanji"
                )
            )
            self.assertEqual(entry["target"], {})
            self.assertTrue(set(entry["seen"]) <= set(support[:12]))
