import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from plotter.phase12.curves import quality_signature
from plotter.phase14.config import load_settings
from plotter.phase14.geometry import infer_gesture
from plotter.phase14.motion import simulate
from plotter.phase21.model import (
    Controls,
    VariationEngine,
    affected,
    context,
    repaired,
    spline_delta,
)


def line(a, b):
    return np.linspace(a, b, 4)[None]


class HierarchicalVariationTests(unittest.TestCase):
    def test_frozen_phase2_repeated_letter_is_preserved(self):
        from plotter.data import read_json
        from plotter.phase2.data import settings
        from plotter.phase2.output import Generator
        from plotter.phase13.render import export_document

        root = Path(__file__).resolve().parents[1]
        saved = root / "runs/phase2/repetition-kan/variant-01.json"
        model = root / "runs/phase2/models/klee.json.gz"
        if not (saved.is_file() and model.is_file()):
            self.skipTest(
                "Phase 2 checkpoints and frozen repetition example are unavailable"
            )
        expected = read_json(saved)
        engine = VariationEngine(
            Generator(settings(root / "phase2.toml")), Controls(), legacy=True
        )
        actual, curves = engine.document(expected["text"], 22026, 1, 24, 0.85)
        with TemporaryDirectory() as directory:
            files = export_document(
                Path(directory), "uniform", actual, curves, "uniform"
            )
            for extension, filename in files.items():
                self.assertEqual(
                    (Path(directory) / filename).read_bytes(),
                    saved.with_suffix(f".{extension}").read_bytes(),
                )

    def test_zero_and_legacy_delegate_without_geometric_changes(self):
        shape = line((11.0, 10.0), (38.0, 27.0))

        def old(text, seed, variant, strength, columns):
            return {
                "glyphs": [
                    {"strokes": [{"curve_parameters": {"segments": shape.tolist()}}]}
                ],
                "args": [text, seed, variant, strength, columns],
            }, [shape]

        g = SimpleNamespace(document=old)
        fresh = VariationEngine(g, Controls(variation=0.0))
        actual, _ = fresh.document("永", 3, 1, 20)
        self.assertEqual(actual, old("永", 3, 0, 0.0, 20)[0])
        legacy = VariationEngine(g, Controls(variation=0.7), legacy=True)
        result, _ = legacy.document("永", 3, 1, 20)
        self.assertEqual(result, old("永", 3, 1, 0.7, 20)[0])

    def test_smooth_field_and_local_repair_preserve_unaffected_stroke(self):
        base = [
            line((9.0, 8.0), (31.0, 8.0)),
            line((20.0, 4.0), (20.0, 16.0)),
            line((55.0, 70.0), (79.0, 78.0)),
        ]
        smooth = spline_delta(
            np.column_stack((np.sin(np.linspace(0, 3, 6)), np.zeros(6))), 4
        )
        np.testing.assert_allclose(smooth[1:, 0], smooth[:-1, 3])
        np.testing.assert_allclose(
            smooth[1:, 1] - smooth[1:, 0], smooth[:-1, 3] - smooth[:-1, 2]
        )
        delta = [
            np.broadcast_to([0.0, 22.0], (1, 4, 2)),
            np.zeros((1, 4, 2)),
            np.broadcast_to([1.0, 0.0], (1, 4, 2)),
        ]
        score = quality_signature(base)
        factors, n = repaired(base, delta, score)
        self.assertGreater(n, 0)
        self.assertLess(factors[0], 1.0)
        self.assertEqual(factors[-1], 1.0)
        for mix in (0.5, 0.83, 1.0):
            self.assertFalse(
                affected(
                    score,
                    quality_signature(
                        [b + mix * f * d for b, f, d in zip(base, factors, delta)]
                    ),
                )
            )

    def test_correlated_context_is_seeded_and_increases_neighbor_correlation(self):
        char = [{"line": 0}] * 250
        independent = np.array(list(context(char, 522, 1, 0.0)))[:, 1]
        correlated = np.array(list(context(char, 522, 1, 0.65)))[:, 1]
        self.assertGreater(
            np.corrcoef(correlated[:-1], correlated[1:])[0, 1]
            - np.corrcoef(independent[:-1], independent[1:])[0, 1],
            0.4,
        )
        np.testing.assert_array_equal(
            correlated, np.array(list(context(char, 522, 1, 0.65)))[:, 1]
        )
        with self.assertRaises(ValueError):
            replace(Controls(), variation=4.0)

    def test_motion_controls_change_speed_and_force_on_same_curve(self):
        config = load_settings(Path(__file__).resolve().parents[1] / "phase14.toml")
        curve = line((2.0, 2.0), (8.0, 5.0))
        item = {"curve": curve, "gesture": infer_gesture(curve, 8.0), "glyph_index": 0}
        base = next(
            p for p in simulate([item], config.human, config.pen) if p.kind == "stroke"
        )
        profile = {"speed": 1.25, "pressure": 1.3, "contact": 1.2}
        alt = next(
            p
            for p in simulate(
                [{**item, "motion_profile": profile}], config.human, config.pen
            )
            if p.kind == "stroke"
        )
        self.assertGreater(alt.force.mean(), base.force.mean())
        self.assertGreater(alt.xy_speed.max(), base.xy_speed.max())
        np.testing.assert_array_equal(base.xy, alt.xy)
