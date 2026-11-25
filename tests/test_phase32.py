import unittest
from pathlib import Path

import numpy as np

from plotter.data import read_json
from plotter.phase32.decode import align_known, decode
from plotter.phase32.evidence import cut_lattice
from plotter.phase32.measure import cutoff_trials, ground_metrics
from plotter.phase32.service import validate_review


def line_pair():
    def edge(a, b, base, geometry, crop):
        return {
            "a": a,
            "b": b,
            "box": [a, 0, b, 8],
            "baseline": base,
            "geometry": geometry,
            "cut": 0.0,
            "single_score": 0.8,
            "crop_scores": crop,
        }

    return {
        "text": "木水",
        "legacy": [{"box": [0, 0, 6, 8]}, {"box": [6, 0, 12, 8]}],
        "ranks": [{"木": 0.55, "本": 0.36}, {"水": 0.99, "火": 0.005}],
        "lattice": [
            [
                edge(0, 6, True, 0.8, {"木": 0.45, "本": 0.42}),
                edge(0, 5, False, 0.1, {"木": 0.52, "本": 0.40}),
            ],
            [
                edge(6, 12, True, 0.8, {"水": 0.9}),
                edge(5, 12, False, 0.1, {"水": 0.91, "火": 0.06}),
            ],
        ],
    }


class DecodeTests(unittest.TestCase):
    def test_context_never_invents_a_character_or_overrides_strong_image(self):
        detected = line_pair()
        hints = [{"木": 0.0, "本": 4.0, "山": 50.0}, {"水": 0.0, "火": 12.0}]
        result = decode(detected, hints, use_context=True, weight=1.0)
        self.assertEqual([x["char"] for x in result], ["本", "水"])
        self.assertEqual(result[0]["box"], [0, 0, 6, 8])
        self.assertNotIn("山", {x["char"] for x in result[0]["alternatives"]})

    def test_boundary_search_uses_one_shared_cut_and_can_hold_labels_fixed(self):
        result = decode(line_pair(), [], use_geometry=True)
        self.assertEqual([x["char"] for x in result], ["木", "水"])
        self.assertEqual(result[0]["box"][2], 5)
        self.assertEqual(result[1]["box"][0], 5)

    def test_frame_contains_baseline_and_alternatives_in_both_orientations(self):
        raster = np.zeros((18, 50), dtype=bool)
        raster[2:14, 2:19] = True
        raster[3:16, 23:46] = True
        for mask, frame, vertical in (
            (raster, [0, 0, 50, 18], False),
            (raster.T, [0, 0, 18, 50], True),
        ):
            original, lattice = cut_lattice(mask, frame, "木水", vertical, 2)
            self.assertEqual(len(original), 2)
            self.assertTrue(
                all(any(edge["baseline"] for edge in edges) for edges in lattice)
            )
            self.assertTrue(
                all(edge["a"] < edge["b"] for edges in lattice for edge in edges)
            )

    def test_known_alignment_records_missing_extra_and_conflict(self):
        token = lambda c: {"char": c, "alternatives": []}
        self.assertEqual(
            [r["status"] for r in align_known("小水", [token("小")])],
            ["aligned", "missing_region"],
        )
        self.assertEqual(
            [
                r["status"]
                for r in align_known("小水", [token("火"), token("小"), token("水")])
            ],
            ["extra_region", "aligned", "aligned"],
        )
        self.assertEqual(align_known("木", [token("水")])[0]["status"], "conflict")


class ReviewTests(unittest.TestCase):
    def test_only_confirmed_human_regions_supply_geometry_metrics(self):
        mask = np.ones((20, 30), bool)
        truth = {"character": "小", "box": [0, 0, 10, 10], "confirmed": False}
        predicted = {"char": "小", "box": [0, 0, 12, 10], "quality": 0.9}
        self.assertIsNone(
            ground_metrics(predicted, truth, mask, cutoff=0.55)["region_iou"]
        )
        result = ground_metrics(
            predicted, {**truth, "confirmed": True}, mask, cutoff=0.55
        )
        self.assertAlmostEqual(result["region_iou"], 10 / 12)
        self.assertEqual(result["neighbor_flag"], 1)
        self.assertEqual(result["teacher_error"], 1)

    def test_threshold_is_chosen_using_only_supplied_validation(self):
        rows = [
            {
                "expected": "木",
                "token": {"char": "木", "quality": 0.9, "box": [0, 0, 10, 10]},
            },
            {
                "expected": "水",
                "token": {"char": "火", "quality": 0.45, "box": [0, 0, 10, 10]},
            },
        ]
        self.assertEqual(cutoff_trials(rows, [0.40, 0.55, 0.70])[0], 0.7)

    def test_review_bounds_and_label_validation(self):
        self.assertEqual(
            validate_review(
                {"character": "Ａ", "box": [0, 0, 12, 10], "confirmed": True},
                [100, 100],
            )["character"],
            "A",
        )
        with self.assertRaises(ValueError):
            validate_review(
                {"character": "木", "box": [0, 0, 120, 10], "confirmed": True},
                [100, 100],
            )


class ResultsTests(unittest.TestCase):
    def test_measured_release_and_validation_partition(self):
        root = Path("runs/phase3.2")
        if not (root / "report.json").is_file():
            self.skipTest("requires the recognition experiment")
        report = read_json(root / "report.json")
        self.assertEqual(report["a_b_identical_pages"], 9)
        self.assertFalse(
            set(report["folds"]["validation"]) & set(report["folds"]["test"])
        )
        self.assertEqual(
            sum(r["transcript_count"] for r in report["summary"] if r["method"] == "A"),
            903,
        )
        self.assertTrue((root / "teacher-audit.csv").is_file())
