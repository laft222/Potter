import unittest

import numpy as np

from plotter.observed_hand.corpus import Sample, clean, lod_snapshot, normalize
from plotter.observed_hand.engine import Engine
from plotter.observed_hand.external import progress
from plotter.observed_hand.motion import Movements
from plotter.observed_hand.preference import rank, select
from plotter.phase23.geometry import polyline

NATIVE = "japanese-native1"
LEARNER = "japanese-learner1"


def example(character, writer, stem, paths, split="train", source="Tegaki"):
    return Sample(character, writer, source, stem, split, tuple(map(clean, paths)))


class ObservedHandTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            example("一", NATIVE, "a", [[[0, 1], [30, 8], [80, 12]]]),
            example("一", NATIVE, "b", [[[1, 3], [40, -3], [85, 4]]]),
            example("一", LEARNER, "c", [[[0, 4], [10, 1], [87, 18]]]),
            example("一", NATIVE, "held", [[[9, 4], [40, 10]]], "test"),
            example(
                "二",
                NATIVE,
                "movement",
                [[[0, 0], [40, 3], [80, 0]], [[0, 40], [80, 30]]],
            ),
        ]

    def test_document_preserves_writer_stroke_order_and_held_split(self):
        engine = Engine(self.records, None)
        doc = engine.document("一一\n二一", method="dictionary")
        self.assertEqual(doc, engine.document("一一\n二一", method="dictionary"))
        g = doc["glyphs"]
        self.assertEqual([x["line"] for x in g], [1, 1, 2, 2])
        self.assertEqual({g[0]["sample_id"], g[1]["sample_id"]}, {"a", "b"})
        self.assertEqual([p["order"] for p in g[2]["strokes"]], [1, 2])
        self.assertTrue(all(x["source_writer"] == NATIVE for x in g))
        for glyph in g:
            for s in glyph["strokes"]:
                curve = np.asarray(s["cubics"])
                np.testing.assert_array_equal(curve[:-1, -1], curve[1:, 0])
        self.assertEqual(
            engine.document("一", style="learner")["glyphs"][0]["sample_id"], "c"
        )

    def test_hybrid_preserves_recorded_paths(self):
        engine = Engine(self.records, None)
        dictionary = engine.document("一二")
        hybrid = engine.document("一二", method="hybrid")
        self.assertEqual(dictionary["glyphs"], hybrid["glyphs"])
        self.assertEqual(hybrid["coverage"], {"Tegaki": 2})

    def test_movement_donor_preserves_direction_and_endpoints(self):
        bank = Movements(self.records)
        options = [s for s in self.records if s.sample_id == "a"]
        p = normalize(options[0].paths)[0]
        prediction, donor = bank.restore(p, "一", NATIVE, np.random.default_rng(19))
        self.assertEqual(donor, "movement")
        np.testing.assert_allclose(prediction[[0, -1]], p[[0, -1]], atol=1e-12)
        self.assertFalse(np.array_equal(prediction, p))

    def test_guard_rejects_wrong_axis_without_changing_accepted_paths(self):
        class Fallback:
            def base(self, char, style, font):
                return [polyline([[0, 0], [80, 0]])], None, None, "control"

        good = example("一", NATIVE, "horizontal", [[[0, 0], [80, 0]]])
        wrong = example("一", NATIVE, "vertical", [[[0, 0], [0, 80]]])
        engine = Engine([good, wrong], None, fallback=Fallback())
        output = engine.document("一", method="guarded")["glyphs"][0]
        self.assertEqual(output["sample_id"], "horizontal")
        accepted = Engine([good], None).document("一")["glyphs"][0]
        self.assertEqual(output, accepted)

    def test_dakuten_keeps_the_captured_body(self):
        plain = example(
            "か", None, "lod", [[[3, 7], [11, 20], [35, 40]]], source="StrokeLOD"
        )
        voiced = example(
            "が",
            None,
            "added",
            [[[3, 7], [11, 20], [35, 40]], [[37, 2], [40, 4]], [[43, 2], [45, 4]]],
            split="template",
            source="Tomoe",
        )
        engine = Engine([plain, voiced], None)
        sample = engine.candidates("が", NATIVE, "dictionary")[0]
        self.assertEqual(sample.source, "StrokeLOD + marks")
        self.assertEqual(len(sample.paths), 3)
        np.testing.assert_array_equal(sample.paths[0], normalize(plain.paths)[0])

    def test_snapshot_strips_unnecessary_metadata(self):
        row = {
            "@id": "capture",
            "license": "https://creativecommons.org/licenses/by/4.0/",
            "character": "unicode:U+3042",
            "contributor": {"age": "unused"},
            "strokes": [{"order": 1, "path": "M 1 2 L 1 2 L 3 5"}],
        }
        self.assertEqual(
            lod_snapshot([row]),
            [{"id": "capture", "character": "あ", "paths": [[[1, 2], [3, 5]]]}],
        )

    def test_log_normal_timing_and_preference_keep_axes_separate(self):
        t = np.linspace(0, 1, 50)
        result = progress(t)
        self.assertAlmostEqual(result[0], 0.0)
        self.assertAlmostEqual(result[-1], 1.0)
        self.assertTrue(np.all(np.diff(result) > 0))
        pairs = [{"pair": "p", "left": "hybrid", "right": "dictionary"}]
        votes = [
            {"pair": "p", "axis": "naturalness", "choice": "right"},
            {"pair": "p", "axis": "readability", "choice": "left"},
        ]
        scores = rank(pairs, votes)
        self.assertEqual(select(scores), "dictionary")
        self.assertEqual(select(scores, "readability"), "hybrid")
