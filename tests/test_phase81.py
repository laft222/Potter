import unittest
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

import numpy as np

from plotter.phase40.ink import film
from plotter.phase80.motion import motion
from plotter.phase81.motion import Policy
from plotter.studio.service import Service, fingerprint

ROOT = Path(__file__).resolve().parents[1]


def noop(*_):
    pass


@unittest.skipUnless(
    (ROOT / "data/kanjivg.zip").is_file(), "run plotter-studio prepare"
)
class RhythmStudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = Service(ROOT / "phase50.toml")

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def run_for(self, mode="dynamic", speed=57, operation="preview"):
        return self.service.run(
            {
                "text": "一十小木永、水の音を聞いた。",
                "settings": {
                    "glyph_engine": "phase81",
                    "shape_mode": mode,
                    "draw_speed": speed,
                    "variation": 0,
                },
            },
            0,
            operation,
            noop,
            noop,
        )

    def test_speed_changes_geometry_only_in_dynamic_mode(self):
        low, high = (self.run_for(speed=speed) for speed in (28, 93))
        fixed, fast_fixed = (self.run_for("fixed", speed) for speed in (28, 93))
        self.assertNotEqual(
            low["track"]["centerline_sha256"], high["track"]["centerline_sha256"]
        )
        self.assertEqual(
            fixed["track"]["centerline_sha256"],
            fast_fixed["track"]["centerline_sha256"],
        )
        self.assertTrue(fast_fixed["cache"]["layout"])
        self.assertNotEqual(
            fixed["track"]["motion_sha256"], fast_fixed["track"]["motion_sha256"]
        )
        self.assertGreater(low["summary"]["seconds"], high["summary"]["seconds"])
        self.assertEqual(low["summary"]["contacts"], high["summary"]["contacts"])

    def test_speed_constraint_and_contact_boundary_observability(self):
        rows = self.run_for()["track"]["events"]
        accel_jumps, mobile_exits = [], []
        self.assertTrue(any(e.get("phrase_prep_s", 0) > 0 for e in rows))
        for row in rows:
            s = row["samples"]
            self.assertTrue(np.isfinite(s["jerk_mm_s3"]).all())
            if row["state"] == "contact" and row["length_mm"]:
                speed, cap, shaped, raw = (
                    np.array(s[key])
                    for key in (
                        "speed_mm_s",
                        "capped_speed_mm_s",
                        "curvature_shaped_speed_mm_s",
                        "requested_speed_mm_s",
                    )
                )
                self.assertTrue(np.all(speed <= cap + 1e-6))
                self.assertTrue(np.all(cap <= shaped + 1e-6))
                self.assertTrue(np.all(shaped <= raw + 1e-6))
                if row["movement_goal"] == "stop":
                    self.assertEqual(speed[-1], 0)
                if row["movement_goal"].endswith("sweep"):
                    mobile_exits.append(speed[-1])
        self.assertGreater(max(mobile_exits), 10)
        for a, b in pairwise(rows):
            first, second = a["samples"], b["samples"]
            self.assertEqual(first["t_s"][-1], second["t_s"][0])
            for key in ("xy_mm", "velocity_mm_s"):
                np.testing.assert_allclose(first[key][-1], second[key][0], atol=1e-7)
            accel_jumps.append(
                np.linalg.norm(
                    np.subtract(first["accel_mm_s2"][-1], second["accel_mm_s2"][0])
                )
            )
        self.assertLess(min(accel_jumps), 1)
        self.assertGreater(max(accel_jumps), 10)

    def test_ink_at_zero_load_and_studio_machine_lock(self):
        track = self.run_for()["track"]
        for e in track["events"]:
            load = e["samples"]["pressure_rel"]
            e["samples"]["pressure_rel"] = [0.0] * len(load)
        for pen in ("oil", "gel"):
            layer = film(track, pen, "phase81")
            self.assertEqual(layer["mean_width_mm"], 0)
            for e in layer["events"]:
                self.assertFalse(any(e["width_mm"]))
                self.assertFalse(any(e["optical_density"]))
        project = self.service.normalize(
            {"text": "木と水。", "settings": {"glyph_engine": "phase80"}}
        )
        old = deepcopy(project)
        del old["settings"]["shape_mode"]
        self.assertEqual(
            self.service.load(old | {"reproduction_sha256": fingerprint(old)})[
                "notice"
            ],
            "",
        )
        project["settings"]["glyph_engine"] = "phase81"
        job = self.service.run(
            {
                "document": project,
                "plotter": {"profile": self.service.plotter_profile.data()},
            },
            0,
            "plotter",
            noop,
            noop,
        )["jobs"][0]
        self.assertTrue(job["verification"]["simulation_ok"])
        self.assertFalse(job["verification"]["release_allowed"])
        self.assertTrue(
            all(not line or line.startswith(";") for line in job["gcode"].splitlines())
        )


class MotionTests(unittest.TestCase):
    def test_constant_speed_control_matches_supplied_arc_mean(self):
        doc = {
            "glyphs": [
                {
                    "strokes": [
                        {
                            "cubics": [[[0, 0], [16, 0], [32, 0], [48, 0]]],
                            "movement": {"goal": "stop"},
                        }
                    ]
                }
            ],
            "frame_units": [[0, 0], [50, 50]],
        }
        control = motion(
            doc, policy=Policy(profile="constant", constant_speed={((0, 0),): 19})
        )
        stroke = next(e for e in control["events"] if e["state"] == "contact")
        self.assertEqual(set(stroke["samples"]["speed_mm_s"]), {19})
        time = stroke["samples"]["t_s"]
        self.assertAlmostEqual(stroke["length_mm"] / (time[-1] - time[0]), 19, places=4)
