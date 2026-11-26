import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from plotter.observed_hand.composition import place_in_cells
from plotter.observed_hand.expanded import lod_expansion, parse_uji
from plotter.observed_hand.video import recover_stroke
from plotter.phase23.geometry import polyline


class OnlineCompositionTests(unittest.TestCase):
    def test_video_direction_follows_first_visible_ink(self):
        ink = np.zeros((38, 44), dtype=bool)
        ink[17:20, 5:37] = True
        first = np.full(ink.shape, -1)
        first[ink] = np.broadcast_to(np.arange(44)[::-1] // 2, ink.shape)[ink]
        p, interval, bridge, evidence = recover_stroke(ink, first, ink)
        self.assertGreater(p[0, 0], p[-1, 0])
        self.assertLess(interval[0], interval[1])
        self.assertEqual(bridge, 0.0)
        self.assertGreater(evidence, 2.0)

    def test_split_membership_survives_extended_captures(self):
        def row(i):
            return {
                "id": f"capture/{i}",
                "character": "あ",
                "paths": [[[0, 0], [1, 2]]],
            }

        with tempfile.TemporaryDirectory() as d:
            base, extra = (Path(d) / f"{v}.json" for v in ("old", "expanded"))
            base.write_text(json.dumps([row(i) for i in range(4)]))
            extra.write_text(json.dumps([row(i) for i in range(4, 10)]))
            result = {r.sample_id: r.split for r in lod_expansion(base, extra)}
        self.assertEqual(result["capture/3"], "test")
        self.assertEqual(result["capture/2"], "validation")
        self.assertEqual(len(result), 10)

    def test_uji_keeps_writer_direction_and_pen_lifts(self):
        sample = next(
            parse_uji(
                [
                    "WORD B trn_UPV_W56-01",
                    " NUMSTROKES 2",
                    " POINTS 3 # 20 10 20 10 20 90",
                    " POINTS 2 # 20 10 47 50",
                ]
            )
        )
        self.assertEqual(sample.writer, "trn_UPV_W56")
        self.assertEqual(sample.split, "train")
        self.assertEqual(sample.character, "B")
        np.testing.assert_array_equal(sample.paths[0], [[20, 10], [20, 90]])
        np.testing.assert_array_equal(sample.paths[1], [[20, 10], [47, 50]])

    def test_layout_only_translates_and_uniformly_scales_new_paths(self):
        paths = polyline([[0, 0], [18, 20], [8, 45]])
        other = polyline([[40, 31], [55, 47], [49, 72]])

        def doc(p):
            return {
                "glyphs": [
                    {
                        "line": 1,
                        "character": "あ",
                        "strokes": [{"cubics": p.tolist(), "width": [3.9] * 4}],
                    }
                ]
            }

        expected = doc(paths)
        place_in_cells(expected, doc(other))
        stroke = expected["glyphs"][0]["strokes"][0]
        delta = (
            np.asarray(stroke["cubics"])[-1, -1] - np.asarray(stroke["cubics"])[0, 0]
        )
        old_delta = paths[-1, -1] - paths[0, 0]
        np.testing.assert_allclose(
            delta / old_delta, delta[0] / old_delta[0], atol=2e-5
        )
        self.assertEqual(stroke["width"], [3.9] * 4)

    def test_neighbor_cells_keep_narrow_letter_from_shrinking(self):
        def frame(mid_width):
            glyphs = []
            for c, x, width in (("A", 0, 24), ("I", 60, mid_width), ("B", 120, 24)):
                p = polyline([[x - width / 2, 0], [x, 4], [x + width / 2, 60]])
                glyphs.append(
                    {"line": 1, "character": c, "strokes": [{"cubics": p.tolist()}]}
                )
            return {"glyphs": glyphs}

        fitted, neighbors = frame(16), frame(16)
        place_in_cells(fitted, frame(2))
        place_in_cells(neighbors, frame(2), preserve_extent=True)

        def height(d):
            p = d["glyphs"][1]["strokes"][0]["cubics"]
            return p[-1][-1][1] - p[0][0][1]

        self.assertGreater(height(neighbors), 2 * height(fitted))
