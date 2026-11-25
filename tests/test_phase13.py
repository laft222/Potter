import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image
from test_plotter import svg

from plotter.data import parse_glyph, read_json
from plotter.geometry import evaluate
from plotter.phase12.curves import LABEL_SIZE, quality_signature
from plotter.phase12.model import curves_from_labels
from plotter.phase13.build import safe_output
from plotter.phase13.letter import compose, varied_curves
from plotter.phase13.render import export_document
from plotter.phase13.selection import choose, common_curves, join_angle, smooth_joins


class LetterTests(unittest.TestCase):
    def glyph(self):
        return parse_glyph(svg("M 19,24 C 38,17 49,37 63,49 C 72,55 77,68 90,77").encode(), "あ", {})

    def test_knot_insertion_and_smoothing_keep_endpoints_and_seams(self):
        glyph = self.glyph()
        original = glyph.strokes[0].cubics
        refined = common_curves(glyph, [original])[0]
        self.assertGreater(len(refined), len(original))
        self.assertTrue(np.allclose(refined[[0, -1], [0, -1]], original[[0, -1], [0, -1]]))
        self.assertTrue(np.allclose(refined[:-1, 3], refined[1:, 0]))
        smooth = smooth_joins([refined])
        self.assertLessEqual(join_angle(smooth), join_angle([refined]))
        self.assertTrue(np.array_equal(smooth[0][:, (0, 3)], refined[:, (0, 3)]))
        self.assertTrue(np.allclose(evaluate(refined, [0, 1]), evaluate(original, [0, 1])))

    def test_missing_outline_selects_a_valid_ordered_candidate(self):
        glyph = self.glyph()
        individual = [glyph.strokes[0].cubics + [1., .5]]
        chosen, reason, candidates, scores = choose(glyph, None, individual, individual, None)
        self.assertIsNone(reason)
        self.assertNotIn("direct", scores)
        self.assertIn(chosen, {"reference", "shared", "individual"})
        self.assertEqual(scores["chosen"]["seam_gap"], 0)
        self.assertEqual(len(candidates["chosen"]), 1)

    def letter_fixture(self):
        glyph = self.glyph()
        base = curves_from_labels(glyph, np.zeros((1, LABEL_SIZE)))
        mode = np.zeros((1, LABEL_SIZE))
        mode[0, 6:] = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2]
        distribution = {"mode_rows": mode.tolist(), "source": "test_fixture"}
        model = {
            "writer": "fixture", "writer_provenance": {}, "source": {}, "variation": distribution,
            "characters": {"あ": {"method": "direct", "curves": {"direct": [base[0].tolist()]}}},
        }
        return glyph, base, model

    def test_varied_letters_are_repeatable_safe_and_keep_whitespace(self):
        glyph, base, model = self.letter_fixture()
        args = (glyph, base, model["variation"], 13, 1, .9, 0)
        a, ratio = varied_curves(*args)
        b, ratio_b = varied_curves(*args)
        self.assertGreater(ratio, 0)
        self.assertEqual(ratio, ratio_b)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(quality_signature(a)["outside"], 0)
        doc, curves = compose("あ あ\nああ", {"あ": glyph}, model, "hash", 13, 1, .9, 23)
        self.assertEqual([row["line"] for row in doc["glyphs"]], [0, 0, 1, 1])
        self.assertGreater(doc["glyphs"][1]["gap_from_previous"], doc["glyphs"][3]["gap_from_previous"])
        self.assertEqual(len(doc["pen_events"]), 4*len(curves))
        self.assertEqual([e["action"] for e in doc["pen_events"][:4]], ["move", "lower", "trace_curve", "lift"])
        z0, _ = compose("ああ", {"あ": glyph}, model, "hash", 5, 0, 0, 23)
        z1, _ = compose("ああ", {"あ": glyph}, model, "hash", 5, 1, 0, 23)
        self.assertEqual(z0["glyphs"], z1["glyphs"])

    def test_ink_changes_rendering_and_keeps_strokes_and_pen_events(self):
        glyph, _, model = self.letter_fixture()
        doc, curves = compose("ああ", {"あ": glyph}, model, "hash", 26, 1, .6, 24)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for style in ("uniform", "tapered"):
                export_document(root, style, doc, curves, style)
                with Image.open(root / f"{style}.png") as preview:
                    preview.verify()
                svg_root = ElementTree.parse(root / f"{style}.svg").getroot()
                centers = [p for p in svg_root.iter() if p.get("data-role") == "centerline"]
                self.assertEqual(len(centers), len(curves))
            a, b = (read_json(root/f"{style}.json") for style in ("uniform", "tapered"))
            self.assertEqual(a["glyphs"], b["glyphs"])
            self.assertEqual(a["pen_events"], b["pen_events"])
            self.assertNotEqual(a["ink_preview"], b["ink_preview"])
            self.assertIsNone(b["glyphs"][0]["strokes"][0]["pressure"])

    def test_existing_output_dirs_are_protected(self):
        with self.assertRaises(ValueError):
            safe_output(Path("runs/phase1.2/new"))
