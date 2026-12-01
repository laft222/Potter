import unittest
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

import numpy as np

from plotter.phase40.ink import film, raster
from plotter.phase80.motion import motion
from plotter.studio.service import Service, fingerprint

ROOT = Path(__file__).resolve().parents[1]


def noop(*_):
    return None


def path(a, b):
    a, b = np.array(a), np.array(b)
    return {
        "cubics": [
            [
                a.tolist(),
                ((2 * a + b) / 3).tolist(),
                ((a + 2 * b) / 3).tolist(),
                b.tolist(),
            ]
        ],
        "movement": {"goal": "stop"},
    }


def examples():
    return {
        "glyphs": [{"strokes": [path((24, 28), (68, 38)), path((68, 38), (103, 52))]}],
        "frame_units": [[0, 0], [125, 95]],
        "pen_sequences": [[[0, 0], [0, 1]]],
    }


class MotionTests(unittest.TestCase):
    def test_zero_load_and_air_produce_no_width_or_ink(self):
        track = motion(examples())
        for event in track["events"]:
            seq = event["samples"]["pressure_rel"]
            event["samples"]["pressure_rel"] = [0] * len(seq)
        layer = film(track, "oil", "phase80", width_mm=0.34)
        self.assertEqual(layer["mean_width_mm"], 0)
        self.assertEqual(len(layer["events"]), 1)
        self.assertTrue(all(x == 0 for row in layer["events"] for x in row["width_mm"]))
        self.assertTrue(
            np.all(np.asarray(raster(track, layer, ((0, 0), (125, 95)), 1)) == 255)
        )

    def test_authored_continuous_contact_has_a_light_transition(self):
        doc = examples()
        normal = motion(doc)["events"][1]
        doc["glyphs"][0]["strokes"][1]["inter_glyph"] = True
        light = motion(doc)["events"][1]
        self.assertTrue(light["light_contact"])
        self.assertTrue(
            np.min(
                np.subtract(
                    light["samples"]["pressure_rel"], normal["samples"]["pressure_rel"]
                )
            )
            < -0.05
        )


@unittest.skipUnless(
    (ROOT / "data/kanjivg.zip").is_file(), "run plotter-studio prepare"
)
class StudioMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = Service(ROOT / "phase50.toml")

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def run_for(self, settings, operation="preview"):
        raw = {"text": "一小木永の", "settings": {"glyph_engine": "phase80"} | settings}
        return self.service.run(raw, 0, operation, noop, noop)

    def test_moving_exit_is_continuous_with_flight(self):
        result = self.run_for({})
        rows = result["track"]["events"]
        goals = {}
        for a, b in pairwise(rows):
            x, y = a["samples"], b["samples"]
            self.assertEqual(x["t_s"][-1], y["t_s"][0])
            np.testing.assert_allclose(x["xy_mm"][-1], y["xy_mm"][0], atol=1e-7)
            np.testing.assert_allclose(
                x["velocity_mm_s"][-1], y["velocity_mm_s"][0], atol=1e-7
            )
            if a["state"] == "contact":
                self.assertEqual(x["pressure_rel"][0], 0)
                self.assertEqual(x["pressure_rel"][-1], 0)
                goals.setdefault(a["movement_goal"], []).append(x["speed_mm_s"][-1])
            else:
                self.assertGreater(max(x["height_rel"]), 0)
                self.assertEqual(max(x["pressure_rel"]), 0)
        self.assertEqual(max(goals["stop"]), 0)
        self.assertGreater(min(goals["right-sweep"]), 8)
        self.assertGreater(min(goals["hook"]), 3)
        self.assertFalse(any(row["code"] == "motion-gap" for row in result["warnings"]))

    def test_controls_update_the_appropriate_output(self):
        a = self.run_for({})
        for setting in ("sweep", "hook", "stop"):
            better = self.run_for({setting: 1.38})
            self.assertNotEqual(
                a["track"]["centerline_sha256"],
                better["track"]["centerline_sha256"],
                setting,
            )
        b = self.run_for({"lift": 1.3, "pressure": 1.25, "draw_speed": 41})
        self.assertEqual(
            a["track"]["centerline_sha256"], b["track"]["centerline_sha256"]
        )
        self.assertTrue(b["cache"]["layout"])
        self.assertNotEqual(a["track"]["motion_sha256"], b["track"]["motion_sha256"])
        self.assertGreater(b["summary"]["seconds"], a["summary"]["seconds"])
        self.assertGreater(
            max(b["track"]["events"][0]["samples"]["height_rel"]),
            max(a["track"]["events"][0]["samples"]["height_rel"]),
        )

    def test_compatible_target_and_old_project_hash(self):
        raw = self.service.normalize(
            {"text": "木と水。", "settings": {"glyph_engine": "phase70"}}
        )
        old = deepcopy(raw)
        del old["settings"]["lift"]
        loaded = self.service.load(old | {"reproduction_sha256": fingerprint(old)})
        self.assertEqual(loaded["notice"], "")
        raw["settings"]["glyph_engine"] = "phase80"
        profile = self.service.plotter_profile.data()
        job = self.service.run(
            {"document": raw, "plotter": {"profile": profile}}, 0, "plotter", noop, noop
        )["jobs"][0]
        self.assertTrue(job["verification"]["simulation_ok"])
        self.assertFalse(job["verification"]["release_allowed"])
        self.assertTrue(
            all(not row or row.startswith(";") for row in job["gcode"].splitlines())
        )


if __name__ == "__main__":
    unittest.main()
