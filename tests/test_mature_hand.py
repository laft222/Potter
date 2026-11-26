import unittest

import numpy as np

from plotter.mature_hand.components import ComponentSpacing
from plotter.mature_hand.motor import (
    contact_anchors,
    local_jerk,
    refine,
    sample_glyph,
    trajectory,
    trim_trace,
)
from plotter.mature_hand.style import STYLE_WRITER, Book, choose_medoid
from plotter.observed_hand.corpus import Sample, normalize
from plotter.observed_hand.engine import Candidate


class EmptyReference:
    def has(self, char):
        return False


def sample(sample_id, line, split="train"):
    return Sample("一", STYLE_WRITER, "Tegaki", sample_id, split, (np.asarray(line),))


class MatureTests(unittest.TestCase):
    def test_medoid_returns_a_recorded_shape_and_modal_topology(self):
        a = Candidate(
            (np.array([[0, 0], [0.5, 0.10], [1, 0.1]]),), "a", "test", None, 0
        )
        b = Candidate(
            (np.array([[0, 0], [0.5, 0.13], [1, 0.1]]),), "b", "test", None, 0
        )
        c = Candidate(
            (np.array([[0, 0], [0.5, 0.22], [1, 0.1]]),), "c", "test", None, 0
        )
        bad = Candidate(a.paths + b.paths, "bad", "test", None, 0)
        best, rest = choose_medoid([a, b, c, bad])
        self.assertIs(best, b)
        self.assertEqual({k.sample_id for k in rest}, {"a", "c"})

    def test_zero_variation_is_identical_for_every_seed_and_keeps_split(self):
        rows = [
            sample("first", [[10, 10], [32, 12], [80, 16]]),
            sample("second", [[10, 13], [36, 19], [80, 19]]),
            sample("held", [[10, 1], [30, 59]], split="test"),
        ]
        book = Book(EmptyReference(), rows, [])
        a = book.make("一一一", seed=22)
        b = book.make("一一一", seed=76)
        self.assertEqual(a["glyphs"], b["glyphs"])
        self.assertNotIn("held", {g["sample_id"] for g in a["glyphs"]})
        self.assertEqual(len({g["sample_id"] for g in a["glyphs"]}), 1)

    def test_movement_protects_contact_corners_and_ends(self):
        paths = normalize(
            [
                np.array([[0.0, 20.0], [20.0, 19.2], [40.0, 20], [80.0, 20.1]]),
                np.array([[38.0, 0.0], [39.5, 52.0], [67.0, 52.0]]),
            ]
        )
        result, audit = refine(paths, 1.8)
        self.assertGreaterEqual(audit["iterations"], 1)
        sample_grid = sample_glyph(paths)
        for i, (a, b) in enumerate(zip(sample_grid, result, strict=True)):
            keep = contact_anchors(sample_grid, i)
            keep[[0, -1]] = True
            np.testing.assert_array_equal(a[keep], b[keep])
        self.assertLessEqual(local_jerk(result), local_jerk(sample_grid) + 0.00001)

    def test_only_overlapping_terminal_retrace_is_trimmed(self):
        trace = np.array(
            [[0, 0], [0.15, 0], [0.25, 0], [0.30, 0], [0.295, 0], [0.282, 0]]
        )
        shortened, edited = trim_trace(trace)
        self.assertTrue(edited)
        np.testing.assert_array_equal(shortened[-1], [0.30, 0])
        hook = trace.copy()
        hook[-2:, 1] = [0.009, 0.032]
        self.assertFalse(trim_trace(hook)[1])

    def test_zero_effort_preserves_geometry(self):
        raw = np.array([[-0.3, 0.0], [0.0, 0.1], [0.3, -0.1]])
        p = sample_glyph([raw])[0]
        q, steps = trajectory(p, np.zeros(len(p), dtype=bool), effort=0.0)
        np.testing.assert_array_equal(p, q)
        self.assertEqual(steps, 0)
        paths, audit = refine([raw], 0.0)
        np.testing.assert_array_equal(paths[0], raw)
        self.assertEqual(audit, {"iterations": 0, "trims": 0})

    def test_component_adjustment_keeps_whole_character_span(self):
        layout = ComponentSpacing(EmptyReference(), [])
        layout.tags = lambda char: (2, [("亻", (0,)), ("匕", (1,))])
        layout.targets = {(0, 0, "亻"): (0.46, 0.13)}
        parts = (
            np.array([[-0.50, -0.05], [-0.10, 0.05]]),
            np.array([[0.04, -0.1], [0.50, 0.10]]),
        )
        after, changed = layout.apply("化", parts)
        self.assertTrue(changed)
        self.assertAlmostEqual(after[0][0, 0], parts[0][0, 0])
        self.assertAlmostEqual(after[1][-1, 0], parts[1][-1, 0])
        self.assertLess(after[0][-1, 0], after[1][0, 0])
