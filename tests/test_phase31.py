import json
import unittest
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

import numpy as np

from plotter.phase23.geometry import polyline
from plotter.phase31.graph import Skeleton, correspondence
from plotter.phase31.metrics import Target, affine, apply
from plotter.phase31.ocr_audit import align, iou
from plotter.phase31.service import validate


class GraphTests(unittest.TestCase):
    def test_branch_splitting_conserves_all_graph_edges(self):
        mask = np.zeros((9, 9), dtype=bool)
        mask[4, 1:8] = mask[1:8, 4] = True
        graph = Skeleton.from_mask(mask)
        self.assertEqual(list(graph.degree).count(4), 1)
        self.assertEqual(list(graph.degree).count(1), 4)
        expected = {
            tuple(sorted((i, j))) for i, ns in enumerate(graph.neighbors) for j in ns
        }
        actual = [
            tuple(sorted((a, b))) for path in graph.edges for a, b in pairwise(path)
        ]
        self.assertEqual(set(actual), expected)
        self.assertEqual(len(actual), len(expected))
        np.testing.assert_array_equal(graph.route([-1]), graph.route([1])[::-1])
        with self.assertRaisesRegex(ValueError, "端点"):
            graph.route([1, 2])

    def test_cycle_and_isolated_ink_are_retained(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[1, 1:5] = mask[4, 1:5] = mask[1:5, 1] = mask[1:5, 4] = True
        mask[7, 7] = True
        graph = Skeleton.from_mask(mask)
        self.assertEqual(len(graph.edges), 2)
        cycle = next(edge for edge in graph.edges if len(edge) > 1)
        self.assertEqual(cycle[0], cycle[-1])
        self.assertEqual(len(cycle), 13)

    def test_kanjivg_only_ranks_observed_graph_paths(self):
        mask = np.zeros((8, 10), dtype=bool)
        mask[5, 1:9] = True
        graph = Skeleton.from_mask(mask)
        guide = polyline([[10, 100], [80, 101]])
        draws = correspondence(graph, [guide], {})
        self.assertEqual([number for number, _, _ in draws], [1])
        self.assertTrue(
            set(map(tuple, draws[0][1])).issubset(set(map(tuple, graph.points)))
        )
        self.assertFalse(correspondence(graph, [guide], {"1": []}))


class MeasurementTests(unittest.TestCase):
    def test_ocr_alignment_counts_omissions_instead_of_dropping_them(self):
        self.assertEqual(
            [item[2] for item in align("小木", "小水土")],
            ["match", "insertion", "substitution"],
        )
        self.assertEqual(
            [item[2] for item in align("小雨中", "小中")],
            ["match", "deletion", "match"],
        )
        self.assertEqual(iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)

    def test_failed_reconstruction_leaves_visible_ink_uncovered(self):
        raw = np.zeros((8, 8), dtype=bool)
        raw[3, 2:5] = True
        target = Target(raw, raw, raw, np.where(raw, 0, 255))
        failed = target.score([])
        self.assertEqual(failed["ink_iou"], 0)
        self.assertEqual(failed["ink_missing"], 1)
        self.assertIsNone(failed["skeleton_chamfer_100"])

    def test_affine_inverse_recovers_geometry(self):
        p = np.array([[0.2, 0.4], [70.0, 99.0]])
        m = affine([2.0, 0.72], [17.0, -9.0])
        np.testing.assert_allclose(apply(apply(p, m), np.linalg.inv(m)), p, atol=1e-12)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.base = {"page_size": [400, 600]}
        self.edits = {
            "character": "子",
            "box": [1, 3, 60, 80],
            "strokes": [[[2, 2], [8, 8]]],
            "matches": {"1": [2, -3]},
            "confirmed": True,
        }

    def test_force_new_coordinates_after_box_or_label_edits(self):
        self.assertEqual(validate(self.edits, self.base, self.edits), self.edits)
        corrected = deepcopy(self.edits)
        corrected["box"][0] += 1
        with self.assertRaisesRegex(ValueError, "先に"):
            validate(corrected, self.base, self.edits)

    def test_confirmation_cannot_create_unobserved_ground_truth(self):
        with self.assertRaisesRegex(ValueError, "参照線"):
            validate({**self.edits, "strokes": []}, self.base, self.edits)
        invalid = {**self.edits, "strokes": [[[2, 2], [float("nan"), 3]]]}
        with self.assertRaisesRegex(ValueError, "参照点"):
            validate(invalid, self.base, self.edits)


class ReplayTests(unittest.TestCase):
    def test_recorded_a_matches_existing_phase30_teacher(self):
        if not Path("runs/phase3.1/report.json").is_file():
            self.skipTest("requires an audit run")
        root = Path("runs/phase3.1")
        report = json.loads((root / "report.json").read_text())
        held = [r for r in report["cases"] if r["category"] == "locked_phase30"]
        self.assertEqual(len(held), 192)
        self.assertTrue(all(r["archive_reproduced"] for r in held))
        row = json.loads((root / "cases/61-46.json").read_text())
        self.assertLess(row["normalization"]["roundtrip_max_cell"], 1e-8)
        self.assertLess(row["a_encoding_max_cell"], 1e-8)
        self.assertEqual(row["methods"]["D"]["review"], "unreviewed")
        self.assertIsNone(row["methods"]["D"]["scores"])
