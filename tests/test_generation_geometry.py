import unittest
from types import SimpleNamespace

import numpy as np

from plotter.phase23.geometry import polyline
from plotter.phase35.metrics import affine_summary, aspect, evaluate
from plotter.phase35.model import StrokeField, samples


def shape(character):
    return SimpleNamespace(
        character=character,
        components=[],
        strokes=[SimpleNamespace(component_path=(), kind=k) for k in ("h", "v")],
    )


class GenerationGeometryTest(unittest.TestCase):
    def test_field_fits_curved_strokes_and_preserves_order(self):
        glyph = shape("甲")
        refs = [polyline([[-20, 0], [20, 0]]), polyline([[0, -20], [0, 20]])]
        observed = [
            polyline([[-20, 0], [0, 6], [20, 0]], smooth=True),
            refs[1] + [3, 0],
        ]
        fitted = StrokeField.fit([(glyph, refs, observed, 1.0)], identity=True)
        predictions = fitted.predict(glyph, refs)
        target = samples(observed)
        self.assertLess(
            np.linalg.norm(samples(predictions) - target),
            np.linalg.norm(samples(refs) - target),
        )
        self.assertEqual(len(predictions), 2)
        for path in predictions:
            np.testing.assert_allclose(path[:-1, -1], path[1:, 0])

    def test_rotation_and_aspect_are_observed_in_fixed_frame(self):
        glyph = shape("甲")
        refs = [polyline([[-20, 0], [20, 0]]), polyline([[0, -10], [0, 10]])]
        rad = np.deg2rad(40)
        matrix = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
        teacher = [p @ matrix.T for p in refs]
        a, _ = affine_summary(samples(refs), samples(teacher))
        self.assertAlmostEqual(a[0], 40)
        result = evaluate(glyph, refs, teacher, refs, samples(teacher).reshape(-1, 2))
        self.assertGreater(result["ink_axis_error_deg"], 20)
        self.assertGreater(
            abs(
                aspect(samples(refs).reshape(-1, 2))
                - aspect(samples(teacher).reshape(-1, 2))
            ),
            0.1,
        )

    def test_unordered_native_branch_does_not_get_teacher_stroke_metrics(self):
        glyph = shape("甲")
        paths = [polyline([[-20, 0], [20, 0]])]
        result = evaluate(glyph, paths, [], paths, samples(paths).reshape(-1, 2))
        self.assertIn("ink_chamfer", result)
        self.assertNotIn("tangent_error_deg", result)
