import json
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from plotter.geometry import glyph_transform
from plotter.phase21.model import spline_delta
from plotter.phase25.common import clean, cloud, variant_of
from plotter.phase25.experiment import presets
from plotter.phase25.layout import optical_distance
from plotter.phase25.marks import apply_marks
from plotter.phase25.service import Composer
from plotter.phase25.shape import decompose
from plotter.phase25.study import Study


class DocumentGeometry(unittest.TestCase):
    def test_optical_gap_is_translation_equivariant(self):
        a = np.array([(8, 0), (9, 2), (9, 4), (3, 6), (2, 8)])
        b = np.array([(20, 0), (20, 2), (15, 4), (17, 6), (20, 8)])
        optical, tight, count = optical_distance(a, b)
        new = optical_distance(a, b + [7, 0])
        self.assertGreater(count, 2)
        np.testing.assert_allclose(new, (optical + 7, tight + 7, count))
        self.assertEqual(clean("て\u3099Ａ４："), "でA4:")


@unittest.skipUnless(
    Path("runs/phase2.5/profiles/index.json").is_file(),
    "requires Phase 2.5 trained profiles",
)
class WriterComposition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        study = Study()
        cls.composer = Composer(study.studio(), study.output, study.previous)
        cls.combinations = presets(cls.composer.meta["writers"])

    def test_geometry_decomposition_reconstructs_displacement(self):
        c = self.composer
        p = c.profile("handwriting_006")["learned"]
        letter = "清"
        g, local = c.mixer.engine.deformation(p, letter, "geometry")
        glyph = c.gen.glyphs[letter]
        fields = decompose(g, local, glyph, c.gen.features(letter)["parts"])
        original = np.asarray(local).reshape(len(glyph.strokes), -1, 2)
        residual = fields["stroke"] + fields["component"] + fields["space"]
        for i, stroke in enumerate(glyph.strokes):
            baseline = glyph_transform(stroke.cubics, g) + spline_delta(
                original[i], len(stroke.cubics)
            )
            rebuilt = glyph_transform(stroke.cubics, fields["whole"]) + spline_delta(
                residual[i], len(stroke.cubics)
            )
            np.testing.assert_allclose(baseline, rebuilt, atol=1e-10)

    def test_legacy_zero_strength_keeps_full_document(self):
        c = self.composer
        request = {"text": "御礼です。", "seed": 31, "columns": 24}
        baseline = c.studio.generate(
            {
                **request,
                "variant": 1,
                "preset": "natural",
                "controls": {"variation": 0.35, "neatness": 1.0},
            }
        )["document"]
        zero = c.render(
            {**request, "recipe": self.combinations["combined"], "strength": 0}
        )
        self.assertEqual(zero, baseline)

    def test_dakuten_changes_only_marks_and_handakuten_keeps_seam(self):
        c = self.composer
        for char in "でだピぱ":
            split = variant_of(char, c.glyphs)
            reference = [s.cubics for s in c.glyphs[char].strokes]
            changed = apply_marks(reference, reference, split, None, 1)
            body = split[2]
            for original, result in zip(reference[:body], changed[:body], strict=True):
                np.testing.assert_array_equal(original, result)
            self.assertGreaterEqual(
                cdist(cloud(changed[:body]), cloud(changed[body:])).min(), 3.2
            )
            if split[1] == "handakuten":
                old, new = reference[-1], changed[-1]
                self.assertAlmostEqual(
                    np.linalg.norm(new[0, 0] - new[-1, -1]),
                    np.linalg.norm(old[0, 0] - old[-1, -1]),
                )

    def test_vertical_motion_and_output_provenance(self):
        c = self.composer
        request = {
            "text": "御礼でA4。\nお茶とパン",
            "direction": "vertical",
            "seed": 12,
            "recipe": self.combinations["combined"],
        }
        doc = c.render(request)
        self.assertEqual(doc, c.render(request))
        self.assertEqual(doc["phase25"]["vertical_source"], "horizontal inference")
        self.assertEqual(doc["phase25"]["profile_license"], "noncommercial research")
        self.assertEqual(doc["glyphs"][3]["training_status"], "reference_extension")
        self.assertEqual(doc["glyphs"][3]["character"], "A")
        self.assertGreater(doc["glyphs"][0]["origin"][0], doc["glyphs"][6]["origin"][0])
        self.assertGreater(doc["glyphs"][1]["origin"][1], doc["glyphs"][0]["origin"][1])
        self.assertEqual(
            c.studio.motion(doc, c.gen, ("gesture", "a1")).keys(), {"gesture", "a1"}
        )
        json.dumps(doc, allow_nan=False)

    def test_weights_are_independent_and_validated(self):
        c = self.composer
        a, b, _ = c.meta["writers"]
        groups = c.weights({"whole": {a: 0.25}, "stroke": {a: 1, b: 1}})
        self.assertEqual(groups, {"whole": {a: 0.25}, "stroke": {a: 0.5, b: 0.5}})
        with self.assertRaises(ValueError):
            c.weights({"layout": {"../../../outside": 1}})
        with self.assertRaises(ValueError):
            c.weights({"stroke": {a: float("nan")}})


if __name__ == "__main__":
    unittest.main()
