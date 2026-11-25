import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from plotter.phase14.config import load_settings, safe_output
from plotter.phase14.experiment import assert_machine_bounds
from plotter.phase14.geometry import (
    Gesture,
    cumulative,
    endpoint_adjustment,
    infer_gesture,
    stations,
)
from plotter.phase14.motion import simulate, speed_envelope
from plotter.phase14.pipeline import cumulative_metrics, pack_phase, run_mode


def line(start, end):
    return np.array([np.linspace(start, end, 4)], dtype=float)


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_settings(Path(__file__).resolve().parents[1]/"phase14.toml")
        cls.a = line([1, 3], [1, 8])
        cls.b = line([8, 2], [4, 8])
        cls.records = [{"curve": item, "gesture": infer_gesture(item, 8), "glyph_index": i}
                       for i, item in enumerate((cls.a, cls.b))]

    def test_geometry_gives_stop_and_sweep_and_order_preserving_endpoint_adjustment(self):
        stop, sweep = (r["gesture"] for r in self.records)
        self.assertEqual((stop.ending, sweep.ending), ("stop", "sweep"))
        modified = endpoint_adjustment(self.b, sweep, 8., 1.)
        self.assertEqual(modified.shape, self.b.shape)
        self.assertGreater(cumulative(modified[0, (0, 3)])[-1], cumulative(self.b[0, (0, 3)])[-1])
        self.assertLess(np.linalg.norm(modified[-1, -1]-self.b[-1, -1]), .3)

    def test_curve_split_checks_chord_allowance_and_endpoint_positions(self):
        cubic = np.array([[[2., 5.], [4., -5.], [-1., 11.], [7., 5.]]])
        points, distance, error = stations(cubic, .28, .025)
        self.assertLessEqual(error, .025)
        self.assertLessEqual(np.diff(distance).max(), .28 + 1e-9)
        np.testing.assert_array_equal(points[[0, -1]], cubic[0, [0, -1]])

    def test_short_stroke_velocity_satisfies_energy_both_directions(self):
        distance = np.linspace(0, 1, 13)
        cap = np.full_like(distance, 100.)
        v = speed_envelope(distance, cap, 100., 0., 0.)
        self.assertAlmostEqual(v.max(), 10.)
        self.assertLessEqual(np.max(np.abs(np.diff(v*v))/(2*np.diff(distance))), 100.+1e-9)

    def test_modes_keep_ink_and_timing_ablation_and_renderer_data_separate(self):
        settings = self.settings
        scene = {"base": self.records, "corrected": self.records, "em_mm": 8}
        _, speed = run_mode(scene, settings, "speed")
        _, pressure = run_mode(scene, settings, "pressure")
        self.assertEqual(len(speed), len(pressure))
        for p, q in zip(speed, pressure, strict=True):
            np.testing.assert_array_equal(p.time, q.time)
            np.testing.assert_array_equal(p.xy, q.xy)
        draw = [p for p in pressure if p.kind=="stroke"]
        self.assertGreater(draw[0].force[-1], 6*draw[1].force[-1])
        self.assertGreater(draw[1].xy_speed[-1], draw[0].xy_speed[-1]+10)
        self.assertIsNone(pack_phase(speed[0], settings.pen, None)["pen_pressure_normalized"])
        self.assertGreater(np.max(draw[0].width), np.min(draw[0].width))

    def test_machine_bounds_continuity_and_holder_response(self):
        settings = self.settings
        machine = settings.machine
        p = simulate(self.records, settings.human, settings.pen, machine)
        metrics = cumulative_metrics(p, self.records, machine, settings.pen)
        assert_machine_bounds(metrics, machine)
        self.assertTrue(metrics["fits_assumed_xy_area"])
        self.assertEqual(metrics["travel_contact_mm"], 0.)
        self.assertGreater(metrics["force_rmse_n"], 0.)
        for previous, next_phase in zip(p, p[1:]):
            self.assertEqual(previous.time[-1], next_phase.time[0])
            np.testing.assert_allclose(previous.xy[-1], next_phase.xy[0], atol=1e-9)
            self.assertAlmostEqual(previous.z[-1], next_phase.z[0], places=9)
            self.assertAlmostEqual(previous.actual_z[-1], next_phase.actual_z[0], places=9)
        for phase in p:
            self.assertTrue(np.all(np.diff(phase.time) > 0))
            if phase.kind=="stroke":
                self.assertEqual((phase.xy_speed[0], phase.xy_speed[-1]), (0., 0.))
        low = replace(machine, xy_acceleration_mm_s2=200.)
        lower = simulate(self.records, settings.human, settings.pen, low)
        for trajectory, limit in ((p, machine), (lower, low)):
            assert_machine_bounds(cumulative_metrics(trajectory, self.records, limit, settings.pen), limit)
        ordinary_travel = next(phase for phase in p if phase.kind == "travel")
        slower_travel = next(phase for phase in lower if phase.kind == "travel")
        self.assertGreater(np.ptp(slower_travel.time), np.ptp(ordinary_travel.time))

    def test_character_path_with_a_hook_differs_from_stop(self):
        xy = np.array([[[2., 1.], [1., 3.], [1., 7.], [3., 8.]],
                       [[3., 8.], [3.5, 8.4], [4., 7.], [4.5, 5.]]])
        g = infer_gesture(xy, 8)
        self.assertEqual(g.ending, "hook")
        self.assertTrue(g.turns)
        self.assertTrue(isinstance(g, Gesture))

    def test_phase14_cannot_write_into_previous_runs(self):
        with self.assertRaises(ValueError):
            safe_output(Path("runs/phase1.3/extra"))
