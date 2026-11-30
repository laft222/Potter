"""Phase 6.0 synthetic units and integration against a published Studio job."""

import itertools
import json
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from plotter.phase60.calibration import PATTERNS, pattern
from plotter.phase60.compiler import MODES, compile_motion, contacts, track_for
from plotter.phase60.profile import alignment, default_profile, profile, tip_offset
from plotter.phase60.service import manifest, plan
from plotter.phase60.verify import summarize, validate

ROOT = Path(__file__).resolve().parents[1]


class MachineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = default_profile()
        cls.circle = pattern("circle")
        cls.code, _ = compile_motion(cls.circle, cls.cfg)

    def test_alignment_tip_offset_and_inverse(self):
        self.assertAlmostEqual(alignment((12, 20), (30, 38)), 45)
        self.assertEqual(tip_offset((12, 20, 8), (14, 19, 7)), [2, -1, -1])
        cfg = replace(self.cfg, paper_angle_deg=30, paper_origin_mm=(35, 135))
        xy = np.array([[0, 0], [12, 18], [-5, 2]])
        expected = [
            35 + 12 * np.cos(np.pi / 6) + 18 / 2,
            135 + 12 / 2 - 18 * np.cos(np.pi / 6),
        ]
        tip = cfg.page_to_tip(xy)
        np.testing.assert_allclose(tip[1], expected, atol=1e-10)
        np.testing.assert_allclose(cfg.tip_to_page(tip), xy, atol=1e-10)

    def test_measured_fixture_registry_and_lock(self):
        raw = self.cfg.data()
        raw.update(
            measurement="Synthetic unit-test values",
            firmware="test fixture",
            surface_points=[
                [12, 12, 8],
                [30, 12, 8.018],
                [12, 40, 8.028],
                [90, 30, 8.096],
            ],
            force_table=[[0, 0], [0.1, 0.6], [0.4, 1.2]],
            ink_table=[[20, 0.35, 0.45]],
        )
        cfg = profile(raw)
        np.testing.assert_allclose(cfg.plane()[0], [0.001, 0.001, 7.976], atol=1e-8)
        self.assertAlmostEqual(cfg.depth(0.5), 0.1)
        self.assertAlmostEqual(cfg.inferred_pressure(0.1), 0.5)
        job = plan(pattern("curve"), cfg, "continuous")
        self.assertTrue(
            job["verification"]["simulation_ok"], job["verification"]["errors"]
        )
        self.assertFalse(job["verification"]["release_allowed"])
        self.assertEqual(len(job["verification"]["release_blockers"]), 1)
        raw["surface_points"] = [[12, 12, 8], [20, 20, 8], [30, 30, 8]]
        with self.assertRaisesRegex(ValueError, "非共線"):
            profile(raw)
        raw["surface_points"] = []
        raw["force_table"] = [[0, 0], [0.2, 0.5], [0.1, 0.8]]
        with self.assertRaisesRegex(ValueError, "厳密"):
            profile(raw)

    def test_geometry_order_round_trip_and_no_executable_commands(self):
        report = validate(self.code, self.cfg)
        self.assertTrue(report["simulation_ok"], report["errors"])
        self.assertFalse(report["release_allowed"])
        self.assertTrue(all(line.startswith(";") for line in self.code.splitlines()))
        rows = report["timeline"]
        lower = next(row for row in rows if row["mode"] == "lower")
        draw = [row for row in rows if row["mode"] == "draw"]
        xy = np.asarray(next(contacts(self.circle))[1])
        offset = np.asarray(self.cfg.tip_offset_mm[:2])
        origin = (
            np.asarray(self.circle["frame_units"][0]) * self.circle["page_mm_per_unit"]
        )
        np.testing.assert_allclose(
            np.asarray(lower["to"][:2]) + offset,
            self.cfg.page_to_tip(xy[0] - origin),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(draw[-1]["to"][:2]) + offset,
            self.cfg.page_to_tip(xy[-1] - origin),
            atol=1e-5,
        )
        midpoint = self.cfg.tip_to_page(np.asarray(draw[2]["to"][:2]) + offset)
        self.assertGreater(midpoint[1], xy[0, 1])
        self.assertEqual(rows[-1]["mode"], "lift")
        self.assertTrue(
            all(b["start_s"] == a["end_s"] for a, b in itertools.pairwise(rows))
        )
        stats = summarize(report, self.cfg)
        self.assertTrue(
            np.all(np.asarray(stats["peak_accel_axis_mm_s2"]) <= self.cfg.accel_mm_s2)
        )
        self.assertLessEqual(stats["peak_z_mm_s"], self.cfg.speed_mm_s[2] + 1e-5)

    def test_reparsed_geometry_blocks_a_valid_but_shifted_toolpath(self):
        original, diagnostics = compile_motion(self.circle, self.cfg)
        shifted = re.sub(
            r"(?<= X)-?[0-9]+\.[0-9]+",
            lambda found: f"{float(found[0]) + 0.4:.5f}",
            original,
        )
        self.assertTrue(validate(shifted, self.cfg)["simulation_ok"])
        with patch(
            "plotter.phase60.service.compile_motion",
            return_value=(shifted, diagnostics),
        ):
            output = plan(self.circle, self.cfg, "response")
        self.assertIsNone(output["gcode"])
        self.assertIn(
            "geometry-roundtrip", {e["code"] for e in output["verification"]["errors"]}
        )
        self.assertGreater(output["reparsed_endpoint_error_mm"], 0.39)

    def test_patterns_and_all_pressure_modes(self):
        for kind in PATTERNS:
            with self.subTest(kind=kind):
                result = plan(pattern(kind), self.cfg, "response")
                self.assertTrue(
                    result["verification"]["simulation_ok"],
                    result["verification"]["errors"],
                )
        results = [plan(pattern("curve"), self.cfg, mode) for mode in MODES]
        self.assertTrue(all(x["verification"]["simulation_ok"] for x in results))
        self.assertEqual(results[0]["stats"]["max_penetration_mm"], 0)
        self.assertEqual(len({r["gcode_sha256"] for r in results}), 4)
        self.assertTrue(
            all(r["max_xy_error_mm"] <= self.cfg.chord_mm + 1e-5 for r in results)
        )
        self.assertLess(
            results[2]["stats"]["command_pressure_mae_at_blocks"],
            results[0]["stats"]["command_pressure_mae_at_blocks"],
        )
        fixed = replace(self.cfg, holder="fixed")
        self.assertTrue(
            plan(pattern("curve"), fixed, "fixed")["verification"]["simulation_ok"]
        )
        with self.assertRaisesRegex(ValueError, "固定式"):
            plan(pattern("curve"), fixed, "response")

    def test_unsafe_dialect_and_status_rejected(self):
        bad = (
            "G28",
            "M104 S200",
            ";SIM M140 S50",
            ";SIM M204 S90000",
            ";SIM G1 X54 Y52 Z8 E2 F600 | draw 1 0.54000",
            ";SIM G1 X54 Y52 Z8 F600 | draw 1 0.54000 ; M104 S200",
            "M1002",
            "M400",
            ";SIM G20",
            ";SIM G91",
            "G1 X10 Y10 Z10 F600",
        )
        for extra in bad:
            with self.subTest(extra=extra):
                output = validate(self.code + extra + "\n", self.cfg)
                self.assertIn("command", {e["code"] for e in output["errors"]})
                self.assertFalse(output["release_allowed"])
                self.assertFalse(output["timeline"])
        self.assertIn(
            "end",
            {
                e["code"]
                for e in validate("\n".join(self.code.splitlines()[:-1]), self.cfg)[
                    "errors"
                ]
            },
        )
        self.assertIn(
            "modal",
            {
                e["code"]
                for e in validate(self.code.replace(";SIM G21", ";SIM G20"), self.cfg)[
                    "errors"
                ]
            },
        )
        self.assertIn(
            "profile",
            {
                e["code"]
                for e in validate(self.code, replace(self.cfg, firmware="changed"))[
                    "errors"
                ]
            },
        )

    def test_check_ranges_feeds_clearance_and_stroke_order(self):
        row = next(x for x in self.code.splitlines() if " | draw " in x)
        tests = {
            "range": re.sub(r"X[-.0-9]+", "X199.00000", row, count=1),
            "axis-speed": re.sub(r"F[0-9]+", "F15000", row, count=1),
            "contact-z": re.sub(r"Z[-.0-9]+", "Z6.00000", row, count=1),
            "stroke-order": row.replace(" | draw 1 ", " | draw 2 "),
        }
        for failure, changed in tests.items():
            with self.subTest(failure=failure):
                report = validate(self.code.replace(row, changed, 1), self.cfg)
                self.assertIn(failure, {e["code"] for e in report["errors"]})
        air = next(x for x in self.code.splitlines() if " | air " in x)
        too_low = re.sub(r"Z[-.0-9]+", "Z8.10000", air, count=1)
        report = validate(self.code.replace(air, too_low, 1), self.cfg)
        self.assertIn("clearance", {e["code"] for e in report["errors"]})
        shifted = plan(
            pattern("curve"), replace(self.cfg, paper_origin_mm=(162, 168)), "response"
        )
        self.assertFalse(shifted["gcode"])
        self.assertTrue(shifted["verification"]["errors"])

    def test_phase5_both_inputs_and_multiple_page_manifest(self):
        cfg = replace(self.cfg, paper_origin_mm=(5, 172))
        names = ["plotter-01-motion.json", "plotter-01-glyphs.json"]
        results = []
        for i, name in enumerate(names, 1):
            data = json.loads((ROOT / "docs/phase5.0-results" / name).read_text())
            job = plan(track_for(data), cfg, "response")
            job.update(page=i, filename=f"page-{i:03d}.simulation.gcode")
            self.assertTrue(
                job["verification"]["simulation_ok"], job["verification"]["errors"][:3]
            )
            results.append(job)
        self.assertEqual(results[0]["contacts"], results[1]["contacts"])
        meta = manifest(results, cfg)
        self.assertTrue(meta["simulation_only"])
        self.assertEqual([r["page"] for r in meta["pages"]], [1, 2])

    def test_cli_machine_mode_cannot_create_files(self):
        with tempfile.TemporaryDirectory() as folder:
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "plotter.phase60",
                    "--pattern",
                    "line",
                    "--target",
                    "machine",
                    "--out",
                    folder,
                ],
                cwd=ROOT,
                capture_output=True,
                check=False,
            )
            self.assertEqual(run.returncode, 2)
            self.assertFalse(list(Path(folder).iterdir()))


if __name__ == "__main__":
    unittest.main()
