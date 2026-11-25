import json
import unittest
from copy import deepcopy
from importlib.util import find_spec

import numpy as np

from plotter.phase30.corpus import audit_split
from plotter.phase30.metrics import describe, errors, resample

TORCH = find_spec("torch") is not None
if TORCH:
    from plotter.phase29.inference import fill
    from plotter.phase30.evaluate import compare, nested_support, paired_transitions


class GeometryTests(unittest.TestCase):
    def test_geometric_features_remove_translation_and_uniform_scale(self):
        strokes = resample(
            [
                np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]]),
                np.array([[0.0, 1.0], [2.0, 2.0]]),
            ]
        )
        a = describe(strokes)
        b = describe([s * 0.08 + [2, -3] for s in strokes])
        for name, value in errors(a, b).items():
            with self.subTest(metric=name):
                self.assertAlmostEqual(value, 0.0, places=9)
        self.assertGreater(a["turn"], 0)
        self.assertGreater(a["stroke_gap"], 0)

    def test_unordered_skeleton_has_only_observable_metrics(self):
        skeleton = describe(
            [np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 1.0]])], skeleton=True
        )
        result = errors(skeleton, skeleton)
        self.assertIsNone(result["turn_error"])
        self.assertIsNone(result["angle_error"])
        self.assertIsNone(result["stroke_gap_error"])
        self.assertEqual(result["chamfer"], 0.0)
        self.assertEqual(result["centroid_error"], 0.0)
        json.dumps(result, allow_nan=False)


class SplitTests(unittest.TestCase):
    def fixture(self):
        short = [
            ("fit", "a", "木"),
            ("validation", "b", "水"),
            ("test", "c", "木"),
            ("validation_support", "b", "土"),
            ("test_support", "c", "山"),
        ]
        split, rows = {}, {}
        for index, (role, writer, char) in enumerate(short):
            page = str(index)
            declared = {
                "sample": f"jawild/{page}/0",
                "writer": writer,
                "character": char,
                "page": page,
                "license": "Apache-2.0",
            }
            split[role] = [declared]
            rows[role] = {
                **declared,
                "source_page": page,
                "image_sha256": "hash" + page,
            }
        return split, rows

    def audit(self, split, rows):
        audit_split(
            split,
            [rows["fit"]],
            [rows["validation_support"], rows["test_support"]],
            {fold: [rows[fold]] for fold in ("validation", "test")},
        )

    def test_seen_character_is_permitted_across_disjoint_fit_and_test_writers(self):
        self.audit(*self.fixture())

    def test_support_cannot_include_held_out_character(self):
        split, rows = self.fixture()
        rows["test_support"]["character"] = split["test_support"][0]["character"] = "木"
        with self.assertRaisesRegex(ValueError, "includes a query character"):
            self.audit(split, rows)

    def test_duplicate_image_with_new_page_filename_is_rejected(self):
        split, rows = self.fixture()
        rows["test_support"]["image_sha256"] = rows["test"]["image_sha256"]
        with self.assertRaisesRegex(ValueError, "Duplicate image content"):
            self.audit(split, rows)

    def test_copy_of_query_row_cannot_enter_another_fold(self):
        split, rows = self.fixture()
        rows["validation_support"] = deepcopy(rows["validation"])
        with self.assertRaisesRegex(ValueError, "Unexpected or duplicate"):
            self.audit(split, rows)


@unittest.skipUnless(TORCH, "requires PyTorch for Phase 2.9 inference")
class PairedTests(unittest.TestCase):
    def test_equal_scores_indicate_no_identification(self):
        curve = describe([np.array([[0.0, 0.0], [1.0, 0.0]])])
        result = compare(curve, curve, curve)
        self.assertEqual(result["own_chamfer"], 0)
        self.assertEqual(result["margin_chamfer"], 0)
        self.assertEqual(result["paired_win"], 0.5)

    def test_transition_keeps_only_same_component_instances(self):
        a = {
            "stage": "before",
            "sample": "a",
            "node": "n",
            "fold": "test",
            "writer": "w",
            "page": "p",
            "own_chamfer": 2.0,
            "margin_chamfer": 0.1,
        }
        b = {**a, "stage": "after", "own_chamfer": 3.0}
        unmatched = {**b, "node": "other", "own_chamfer": 10.0}
        result = paired_transitions(
            [a, b, unmatched], ("sample", "node"), [("before", "after")]
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["delta_own_chamfer"], 1)
        self.assertEqual(result[0]["worsened"], 1)

    def test_budget_prefixes_are_seeded_and_observe_different_exposures(self):
        rows = [
            {"sample": str(i), "character": char} for i, char in enumerate("木木水土山")
        ]
        diverse = nested_support(rows, 10, "diverse_first")
        repeated = nested_support(rows, 10, "repeats_first")
        self.assertEqual(len({r["character"] for r in diverse[:4]}), 4)
        self.assertEqual([r["character"] for r in repeated[:2]], ["木", "木"])
        self.assertEqual(diverse, nested_support(rows[::-1], 10, "diverse_first"))

    def test_isotropic_fill_preserves_aspect_and_fits_destination(self):
        original = np.array([[[0.0, 0.0], [0.8, 0.3]]])
        box = np.array([[10.0, 10.0], [30.0, 40.0]])
        stretched = fill(original, box)
        isotropic = fill(original, box, preserve_aspect=True)
        np.testing.assert_allclose(
            np.ptp(stretched.reshape(-1, 2), axis=0), [20.0, 30.0]
        )
        np.testing.assert_allclose(
            np.ptp(isotropic.reshape(-1, 2), axis=0), [20.0, 7.5]
        )
        flat = fill(np.array([[[0.0, 0.0], [0.8, 0.0]]]), box, preserve_aspect=True)
        np.testing.assert_allclose(flat[0, :, 1], [25.0, 25.0])


@unittest.skipUnless(TORCH, "requires PyTorch for Phase 2.9 inference")
class ReplayTests(unittest.TestCase):
    def test_tracing_observes_but_does_not_change_default_repair(self):
        from pathlib import Path

        from plotter.phase28.inference import integrity, signature
        from plotter.phase30.corpus import Study
        from plotter.phase30.engine import Analysis

        if not all(
            Path(p).is_file()
            for p in ("data/kanjivg.zip", "runs/phase2.9/model.json.gz")
        ):
            self.skipTest("requires Phase 2.9 artifacts and a prepared KanjiVG archive")

        base = Analysis(Study())
        engine = base.with_support(base.support)
        writer = "jawild_8"
        char = "議"
        bare, note = engine.glyph(char, "f", writer)
        traced, trace = engine.glyph(char, "f", writer, trace=True)
        self.assertNotIn("pre_repair", note)
        self.assertEqual(len(trace["pre_repair"]), len(traced))
        routed = [r for r in trace["routes"].values() if "native_points" in r]
        self.assertTrue(routed)
        for route in routed:
            self.assertNotEqual(route["character"], char)
            self.assertNotEqual(route["writer"], "jawild_3")
        for a, b in zip(bare, traced, strict=True):
            np.testing.assert_array_equal(a, b)
        reference = signature([s.cubics for s in engine.gen.glyphs[char].strokes])
        control, _ = engine.glyph(char, "a", writer)
        self.assertLessEqual(
            integrity(reference, signature(traced)),
            integrity(reference, signature(control)),
        )
