import unittest
from pathlib import Path

import numpy as np

from plotter.phase26.corpus import Study
from plotter.phase26.geometry import repair_stroke, seams
from plotter.phase26.service import Exhibition, stroke_arrays, wrap


class CurveRepair(unittest.TestCase):
    def test_small_reference_free_fold_is_reduced_with_fixed_ends(self):
        baseline = np.array(
            [
                [[0.0, 0.0], [5.0, 0.0], [9.0, 0.0], [12.0, 0.0]],
                [[12.0, 0.0], [16.0, 0.0], [19.0, 0.0], [24.0, 0.0]],
            ]
        )
        jitter = baseline.copy()
        jitter[1, 1, 1] = 1.4
        repaired = repair_stroke(jitter, baseline, 5.0, 1.0)
        np.testing.assert_array_equal(repaired[:, (0, 3)], jitter[:, (0, 3)])
        self.assertLess(seams(repaired).angle[0], seams(jitter).angle[0] * 0.5)

    def test_reference_corner_is_left_intact(self):
        corner = np.array(
            [
                [[0.0, 0.0], [5.0, 0.0], [9.0, 0.0], [12.0, 0.0]],
                [[12.0, 0.0], [16.0, 4.0], [19.0, 6.0], [24.0, 9.0]],
            ]
        )
        np.testing.assert_array_equal(repair_stroke(corner, corner, 5.0, 1.0), corner)

    def test_wrapping_keeps_text_and_uses_punctuation_boundaries(self):
        original = "あいうえお、かきくけこ。RoomB2です。"
        result = wrap(original, 10)
        self.assertEqual(result.replace("\n", ""), original)
        self.assertFalse(
            any(line.startswith(("。", "、")) for line in result.splitlines())
        )
        self.assertIn("RoomB2", result)


@unittest.skipUnless(
    Path("runs/phase2.6/model.json").is_file(), "requires Phase 2.6 trained profiles"
)
class ExhibitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        study = Study()
        cls.exhibit = Exhibition(
            study.studio, study.output, study.phase25, study.phase24
        )

    def test_legacy_routes_to_unmodified_composer(self):
        p = {"text": "御礼で A4。", "variation": 0.35, "seed": 7, "columns": 24}
        expected = self.exhibit.composer.render(
            {**self.exhibit.presets()["letter"], **p}
        )
        self.assertEqual(self.exhibit.render(p, "legacy"), expected)
        self.assertEqual(
            self.exhibit.render({**p, "strength": 0.0}),
            self.exhibit.render({**p, "strength": 0.0}, "legacy"),
        )

    def test_refinement_is_repeatable_and_preserves_pen_events(self):
        request = {"text": "ピアノの響き。Ａ４", "seed": 12, "direction": "vertical"}
        result = self.exhibit.render(request)
        self.assertEqual(result, self.exhibit.render(request))
        self.assertEqual(result["text"], "ピアノの響き。A4")
        self.assertGreater(result["phase26"]["geometry"]["marked_glyphs"], 0)
        traces = {
            (g["glyph_index"], s["stroke_id"]): s
            for g in result["glyphs"]
            for s in g["strokes"]
        }
        for event in result["pen_events"]:
            if event["action"] in ("move", "lift"):
                stroke = traces[event["glyph_index"], event["stroke_id"]]
                self.assertEqual(
                    event["position"],
                    stroke["end" if event["action"] == "lift" else "start"],
                )
        starts = [s["start"] for s in traces.values()]
        self.assertGreaterEqual(min(x for a in starts for x in a), 0)
        self.assertTrue(
            all(
                np.isfinite(p).all() for g in result["glyphs"] for p in stroke_arrays(g)
            )
        )

    def test_writer_and_character_holdouts_excluded_from_profiles(self):
        e = self.exhibit
        for writer, source in e.model["profiles"].items():
            self.assertEqual(e.model["writers"][writer]["role"], "fit")
            self.assertFalse(
                set(source["characters"]) & set(e.model["fit_chars_excluded"])
            )
