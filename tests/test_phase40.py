import unittest
from copy import deepcopy
from itertools import pairwise

import numpy as np

from plotter.data import stroke_cubics
from plotter.natural_hand.render import bounds
from plotter.phase40.ink import film, line_mean, raster, sample_distance
from plotter.phase40.motion import centerline_digest, motion


def page(*paths, groups=None):
    result = {
        "text": "試",
        "style": "fluent",
        "glyphs": [
            {
                "character": "試",
                "strokes": [
                    {"cubics": stroke_cubics(spec).tolist(), "width": [3.5] * 4}
                    for spec in paths
                ],
            }
        ],
    }
    if groups is not None:
        result["pen_sequences"] = groups
    return result


class MotionTests(unittest.TestCase):
    def test_path_ends_order_and_timed_contact_boundaries(self):
        source = page("M0 0 L61 0 L61 44", "M21 17 C24 41 50 39 82 42")
        snapshot = deepcopy(source)
        stream = motion(source)
        self.assertEqual(source, snapshot)
        self.assertEqual(centerline_digest(source), stream["centerline_sha256"])
        self.assertEqual(stream, motion(source))
        self.assertEqual(
            [e["state"] for e in stream["events"]],
            ["contact", "pen_up", "contact", "pen_up"],
        )
        for a, b in pairwise(stream["events"]):
            self.assertEqual(a["samples"]["t_s"][-1], b["samples"]["t_s"][0])
            self.assertEqual(a["samples"]["xy_mm"][-1], b["samples"]["xy_mm"][0])
            self.assertEqual(
                a["samples"]["velocity_mm_s"][-1], b["samples"]["velocity_mm_s"][0]
            )
        for e in stream["events"]:
            s = e["samples"]
            self.assertTrue(np.all(np.diff(s["t_s"]) > 0))
            self.assertEqual(s["pressure_rel"][0], 0)
            self.assertEqual(s["pressure_rel"][-1], 0)
            if e["state"] == "pen_up":
                self.assertFalse(any(s["pressure_rel"]))
            else:
                self.assertGreater(max(s["pressure_rel"]), 0.30)
                self.assertLessEqual(e["curve_error_bound_mm"], 0.025)
        self.assertEqual(stream["events"][0]["samples"]["xy_mm"][-1], [6.1, 4.4])

    def test_corner_slows_down_in_contact(self):
        e = motion(page("M0 0 L50 0 L50 47"))["events"][0]
        s = e["samples"]
        turning = int(np.argmax(np.abs(s["curvature_mm_inv"])))
        center = np.asarray(s["speed_mm_s"])[
            len(s["t_s"]) // 6 : 4 * len(s["t_s"]) // 5
        ]
        self.assertLess(s["speed_mm_s"][turning], np.median(center))

    def test_authored_link_is_a_single_light_contact(self):
        source = page(
            "M0 0 L25 0",
            "M25 0 L50 0",
            "M50 0 L75 0",
            groups=[[[0, 0], [0, 1], [0, 2]]],
        )
        source["glyphs"][0]["strokes"][1]["inter_glyph"] = True
        result = motion(source)
        self.assertEqual(len(result["events"]), 2)
        stroke = result["events"][0]
        self.assertTrue(stroke["light_contact"])
        p = np.asarray(stroke["samples"]["pressure_rel"])
        x = np.asarray(stroke["samples"]["xy_mm"])[:, 0]
        self.assertLess(
            np.mean(p[(x > 3.6) & (x < 4.6)]), np.mean(p[(x > 5.3) & (x < 6.4)])
        )

    def test_invalid_contact_order_and_jump_are_rejected(self):
        ordered = page("M0 0 L10 0", "M20 8 L30 0", groups=[[[0, 1]], [[0, 0]]])
        with self.assertRaisesRegex(ValueError, "cover all strokes"):
            motion(ordered)
        ordered["pen_sequences"] = [[[0, 0], [0, 1]]]
        with self.assertRaisesRegex(ValueError, "Discontinuous"):
            motion(ordered)


class InkTests(unittest.TestCase):
    def test_same_motion_produces_different_pens_and_matches_mean_width(self):
        doc = page("M0 0 C23 0 59 18 62 63")
        track = motion(doc)
        oil = film(track, "oil", "G", width_mm=0.36)
        gel = film(track, "gel", "G", width_mm=0.36)
        distance = sample_distance(track["events"][0]["samples"]["xy_mm"])
        for stamp in (oil, gel):
            self.assertAlmostEqual(
                line_mean(np.asarray(stamp["events"][0]["width_mm"]), distance),
                0.36,
                places=6,
            )
            self.assertEqual(stamp["source_motion_sha256"], track["motion_sha256"])
        self.assertNotEqual(
            raster(track, oil, bounds(doc)).tobytes(),
            raster(track, gel, bounds(doc)).tobytes(),
        )

    def test_speed_and_pressure_ablation_have_independent_inputs(self):
        doc = page("M0 0 C20 14 60 16 62 0")
        track = motion(doc)
        altered = deepcopy(track)
        values = altered["events"][0]["samples"]["pressure_rel"]
        values[:] = [x / 2 for x in values]
        self.assertEqual(film(track, "oil", "C"), film(altered, "oil", "C"))
        self.assertNotEqual(film(track, "oil", "B"), film(altered, "oil", "B"))

    def test_paint_layer_rejects_another_motion_with_the_same_centerline(self):
        doc = page("M0 0 L60 0")
        nominal = motion(doc)
        doc["style"] = "quick"
        faster = motion(doc)
        self.assertEqual(nominal["centerline_sha256"], faster["centerline_sha256"])
        with self.assertRaisesRegex(ValueError, "different time series"):
            raster(faster, film(nominal), bounds(doc))

    def test_stationary_dot_uses_dwell_with_ink_and_no_false_velocity(self):
        source = page("M10 10 C10 10 10 10 10 10")
        track = motion(source)
        e = track["events"][0]
        self.assertEqual(e["orientation"], "stationary")
        self.assertFalse(any(e["samples"]["speed_mm_s"]))
        self.assertGreater(max(e["samples"]["pressure_rel"]), 0)
        actual = raster(track, film(track), bounds(source), 2.0)
        self.assertLess(np.asarray(actual).min(), 180)
