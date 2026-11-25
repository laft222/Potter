import unittest

import numpy as np

from plotter.natural_hand.render import bounds, raster
from plotter.phase23.geometry import polyline
from plotter.rhythm.layout import affine, compose, points, shape_gap
from plotter.rhythm.model import generate, relation


def sample_doc(direction="horizontal"):
    text = "春と3。\nAら"
    glyphs = []
    for i, c in enumerate(text.replace("\n", "")):
        # Simple joined curves with enough length for endpoint guards.
        p = polyline([[0.0, 0.0], [18.0, -6.0], [29.0, 1.0], [39.0, 23.0]], smooth=True)
        line = 1 if i < 4 else 2
        slot = i if line == 1 else i - 4
        offset = (
            np.array([slot * 94.0, (line - 1) * 124.0])
            if direction == "horizontal"
            else [-(line - 1) * 118.0, slot * 96.0]
        )
        glyphs.append(
            {
                "character": c,
                "line": line,
                "source": "synthetic",
                "strokes": [
                    {
                        "order": 1,
                        "id": str(i),
                        "cubics": (p + offset).tolist(),
                        "width": [2.0, 3.0, 3.0, 2.0],
                    }
                ],
            }
        )
    return {
        "text": text,
        "direction": direction,
        "style": "clear",
        "seed": 13,
        "glyphs": glyphs,
    }


def profile():
    p = {
        "size": {"kanji": 0.0},
        "gap": 0.2,
        "slope_sd": 0.01,
        "pitch": 1.6,
        "pitch_sd": 0.14,
        "indent_sd": 0.3,
        "cov": np.eye(4).tolist(),
        "ar": (np.eye(4) * 0.5).tolist(),
        "error_cov": (np.eye(4) * 0.75).tolist(),
        "scale": [0.12, 0.04, 0.07, 0.1],
    }
    return {
        "selection": {"horizontal": "ar", "vertical": "ar"},
        "profiles": {"horizontal": p, "vertical": p},
    }


class RhythmTests(unittest.TestCase):
    def test_width_order_continuity_and_seed_are_preserved(self):
        for direction in ("horizontal", "vertical"):
            with self.subTest(direction=direction):
                document = sample_doc(direction)
                output = compose(document, profile(), "balanced")
                self.assertEqual(output, compose(document, profile(), "balanced"))
                self.assertEqual(
                    [g["line"] for g in output["glyphs"]], [1, 1, 1, 1, 2, 2]
                )
                for a, b in zip(document["glyphs"], output["glyphs"], strict=True):
                    self.assertEqual(a["character"], b["character"])
                    self.assertEqual(a["strokes"][0]["width"], b["strokes"][0]["width"])
                    p = np.asarray(b["strokes"][0]["cubics"])
                    np.testing.assert_allclose(p[:-1, -1], p[1:, 0])
                x = [
                    points([np.asarray(g["strokes"][0]["cubics"])]).mean(0)
                    for g in output["glyphs"]
                ]
                if direction == "horizontal":
                    self.assertGreater(x[4][1], x[0][1])
                else:
                    self.assertLess(x[4][0], x[0][0])

    def test_vertical_pitch_varies_for_widely_spaced_manuscripts(self):
        model = profile()
        model["profiles"]["vertical"].update(pitch=2.33, pitch_sd=1.02)
        doc = sample_doc("vertical")
        advances = [
            compose(doc | {"seed": seed}, model, "balanced")["lines"][0]["pitch"]
            for seed in range(12)
        ]
        self.assertGreater(np.ptp(advances), 5.0)

    def test_rotation_and_shear_have_independent_controls(self):
        p = np.array([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]])
        r = affine([p], np.zeros(2), angle=np.pi / 4, shear=0.0, scale=1.0)[0]
        s = affine([p], np.zeros(2), angle=0.0, shear=0.25, scale=1.0)[0]
        self.assertAlmostEqual(r[-1, -1, 0], 0.0)
        self.assertEqual(s[-1, -1, 1], 3.0)

    def test_optical_gap_chooses_minimum_clearance(self):
        grid = np.array([[x, y] for x in (0.0, 10.0) for y in range(12)])
        shift = shape_gap(grid, grid + 11, 0, 4.0, 6.0)
        self.assertGreaterEqual((grid + 11)[:, 0].min() + shift - grid[:, 0].max(), 6.0)

    def test_process_and_correlation_do_not_cross_line_boundaries(self):
        p = profile()["profiles"]["horizontal"]
        a = np.random.default_rng(4)
        b = np.random.default_rng(4)
        np.testing.assert_allclose(generate(16, "ar", p, a), generate(16, "ar", p, b))
        for mode in ("iid", "ar", "gp", "pink"):
            self.assertEqual(generate(21, mode, p, a).shape, (21, 4))
        values = np.tile([1.0, 2.0, 3.0, 4.0], (7, 1)) * np.arange(7)[:, None]
        self.assertAlmostEqual(relation([values, -values], 1)[0, 0], 1.0, places=1)

    def test_shared_render_frame_preserves_image_dimensions(self):
        d = sample_doc()
        a = compose(d, profile(), "balanced")
        versus = np.array([bounds(d), bounds(a)])
        frame = (versus[:, 0].min(0), versus[:, 1].max(0))
        self.assertEqual(
            raster(d, 0.5, frame=frame).size, raster(a, 0.5, frame=frame).size
        )
