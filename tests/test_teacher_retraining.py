import unittest

import numpy as np

from plotter.phase23.geometry import polyline
from plotter.phase34.generate import svg
from plotter.phase34.lines import glyph_boxes, place, statistics
from plotter.phase34.source import validate_split
from plotter.phase34.teacher import assign, calibrate


class TeachersTest(unittest.TestCase):
    def test_assign_keeps_one_route_per_stroke_and_records_direction(self):
        up = polyline([[2.0, 1.0], [2.0, 18.0]])
        across = polyline([[1.0, 10.0], [19.0, 10.0]])
        found = assign([up, across], [across, up[::-1, ::-1]], 2.0)
        self.assertEqual(
            {i: result[:2] for i, result in found.items()},
            {0: (1, True), 1: (0, False)},
        )

    def test_ambiguous_or_short_routes_leave_teacher_unmodified(self):
        stroke = polyline([[0, 0], [20, 0]])
        close = [stroke, stroke + [0, 0.1], polyline([[0, 0], [2, 0]])]
        self.assertEqual(assign([stroke], close, 1.0), {})

    def test_aspect_calibration_preserves_order_and_curve_endpoints_connect(self):
        shape = [polyline([[0, 0], [4, 3], [9, 9]])]
        paths = calibrate(shape, 0.3, 1.0, shape)
        self.assertGreater(np.ptp(paths[0][..., 0]), np.ptp(paths[0][..., 1]))
        np.testing.assert_allclose(paths[0][0, -1], paths[0][1, 0])
        np.testing.assert_array_equal(calibrate(shape, 0.3, 0.0, shape)[0], shape[0])

    def test_split_checks_held_classes_pages_and_image_bytes(self):
        fit = {
            "sample": "s1",
            "source_page": "1",
            "image_sha256": "foo",
            "character": "山",
        }
        held = {
            "sample": "s2",
            "source_page": "2",
            "image_sha256": "bar",
            "character": "川",
        }
        validate_split([fit], [held])
        for field, value in fit.items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_split([fit], [{**held, field: value}])

    def test_layout_changes_gaps_without_scaling_glyphs(self):
        glyphs = [
            [polyline([[0.0, 0.0], [20.0, 50.0]])],
            [polyline([[0.0, 0.0], [35.0, 50.0]])],
        ]
        placed = place(glyphs, "山川", "horizontal", "writer_gap", 0.1)
        boxes = glyph_boxes(placed)
        np.testing.assert_allclose(statistics(boxes, 0)["gap"], [0.1])
        np.testing.assert_allclose(np.diff(boxes, axis=1)[:, 0], [[20, 50], [35, 50]])

    def test_svg_serializes_strokes_in_the_given_order(self):
        a = polyline([[10.0, 0.0], [11.0, 4.0]]).tolist()
        b = polyline([[2.0, 0.0], [3.0, 4.0]]).tolist()
        document = {
            "text": "A & B",
            "glyphs": [{"strokes": [{"cubics": a}, {"cubics": b}]}],
        }
        out = svg(document)
        self.assertIn("A &amp; B", out)
        self.assertLess(out.index("M 10.0000"), out.index("M 2.0000"))
