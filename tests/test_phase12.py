import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_plotter import svg

from plotter.data import parse_glyph, write_json
from plotter.geometry import evaluate
from plotter.phase12.benchmark import (
    choose_support,
    group_for,
    measured_repeat_distances,
    partitions,
)
from plotter.phase12.curves import (
    KNOTS,
    LABEL_SIZE,
    LOCAL_SIZE,
    field_basis,
    new_quality_issues,
    quality_signature,
    warp_glyph,
)
from plotter.phase12.data import observed_samples, polyline_cubics
from plotter.phase12.features import FeatureStore
from plotter.phase12.model import (
    adapt_writer,
    curves_from_labels,
    style_labels,
    train_population,
    variant,
    variation_distribution,
)
from plotter.phase12.neural import graph_matrices, loss_and_grad
from plotter.phase12.outputs import assemble_text, document_svg, kana_text
from plotter.stroke_metrics import compare_curves


class Phase12Tests(unittest.TestCase):
    def glyphs(self):
        return {
            c: parse_glyph(svg(path).encode(), c, {}) for c, path in zip("あカつに",
                ("M 10,30 L 80,30 L 90,59", "M 45,15 L 45,79",
                 "M 14,35 C 51,16 88,17 91,59", "M 14,49 L 62,49"))
        }

    def training(self, glyphs):
        return [{"writer": writer, "character": c, "confidence": .9, "global": [dx, 0, 0, 0, 0, 0],
                 "local": [[0]*LOCAL_SIZE], "kind": "font_estimated"}
                for writer, dx in (("a", -2), ("b", 2)) for c in glyphs]

    def test_piecewise_spline_preserves_reference_and_displacement_knots(self):
        glyph = self.glyphs()["あ"]
        c = glyph.strokes[0].cubics
        offset = np.column_stack((np.arange(6.), .6*np.sin(np.arange(6.))))
        result = warp_glyph(glyph, np.zeros(6), [offset.ravel()])[0]
        t = np.unique(np.r_[0, .5, 1, KNOTS])
        actual = np.concatenate((result[:, 0], result[-1:, 3]))
        np.testing.assert_allclose(actual, evaluate(c, t)+field_basis(t)@offset, atol=1e-9)
        np.testing.assert_allclose(result[:-1, 3], result[1:, 0])

    def test_writer_adapts_translation_on_character_outside_support(self):
        glyphs = self.glyphs()
        feats = FeatureStore(glyphs)
        training = self.training(glyphs)
        model = train_population(training, feats, 7, methods=("statistics",))
        support = [{"writer": "new", "character": c, "confidence": 1., "global": [7, -3, 0, 0, 0, 0],
                    "local": [[0]*LOCAL_SIZE], "kind": "observed_pen"} for c in ("あ", "カ", "つ")]
        embedding = adapt_writer(model, support, feats, "statistics")
        glyph = glyphs["に"]
        target = [glyph.strokes[0].cubics + [7, -3]]
        none = style_labels(model, feats("に"), "statistics", np.zeros_like(embedding))
        after = style_labels(model, feats("に"), "statistics", embedding)
        e0 = compare_curves(curves_from_labels(glyph, none), target)[0]["stroke_chamfer"]
        e1 = compare_curves(curves_from_labels(glyph, after), target)[0]["stroke_chamfer"]
        self.assertLess(e1, e0/2)

    def test_neural_gradient_for_dense_and_two_graph_relations(self):
        rng = np.random.default_rng(82)
        x, target = rng.normal(size=(4, 3)), rng.normal(size=(4, 2))
        w = np.full(4, .25)
        block = {"near": np.roll(np.eye(4), 1, axis=1), "contact": np.roll(np.eye(4), 2, axis=1)}
        for edges in ((), graph_matrices([block])):
            shapes = [(3, 3), (3,), (3*(1+len(edges)), 3), (3,), (3, 2), (2,)]
            theta = rng.normal(0, .3, size=sum(int(np.prod(s)) for s in shapes))
            objective = (shapes, x, target, w, edges, .01)
            _, actual = loss_and_grad(theta, *objective)
            numeric = []
            for i in range(len(theta)):
                radius = np.zeros_like(theta)
                radius[i] = 1e-5
                a = loss_and_grad(theta+radius, *objective)[0]
                b = loss_and_grad(theta-radius, *objective)[0]
                numeric.append((a-b)/(2e-5))
            np.testing.assert_allclose(actual, numeric, atol=1e-7)

    def test_family_holdout_and_support_selection_do_not_mix_scripts_or_marks(self):
        self.assertEqual(group_for("ト"), group_for("ど"))
        self.assertEqual(group_for("ば"), group_for("パ"))
        self.assertEqual(group_for("カ"), group_for("ゕ"))
        samples = [{"character": c, "writer": "writer"}
                   for c in "あいうえおかきくけこさしすせそたちつてとドばパぁ"]
        split = partitions(samples, 17)
        self.assertFalse(set(split["train"]) & set(split["test"]))
        self.assertFalse(set(split["development"]) & set(split["test"]))
        support = choose_support(samples, "writer", split["train"], 17)
        self.assertTrue(all(group_for(x["character"]) in split["train"] for batch in support for x in batch))

    def test_observed_pen_import_and_repeat_variation(self):
        glyphs = self.glyphs()
        source = {"schema_version": 1, "coordinate_system": "kanjivg_109_top_left",
                  "writer_id": "fixture", "provenance": {"source": "unit-test synthetic coordinates",
                                                          "license": "fixture", "measurement": "simulated"}}
        source["records"] = [{"character": "カ", "sample_id": str(i),
                              "strokes": [[[42+i*2, 17], [42+i*2, 40], [42+i*2, 80]]]} for i in range(4)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"samples.json"
            write_json(path, source)
            provenance, samples = observed_samples(path, glyphs)
        self.assertEqual(provenance["kind"], "observed_pen")
        self.assertEqual(len(measured_repeat_distances(samples)), 1)
        distribution = variation_distribution(None, samples, FeatureStore(glyphs), "statistics")
        self.assertEqual(distribution["source"], "within_writer_glyph_observed_repeats")
        self.assertGreater(np.linalg.norm(distribution["mode_rows"]), 0)
        with self.assertRaises(ValueError):
            polyline_cubics([[1, 1], [1, 1]])

    def test_guard_is_deterministic_and_kana_document_exports_pen_states(self):
        glyphs = self.glyphs()
        feats = FeatureStore(glyphs)
        model = train_population(self.training(glyphs), feats, 10, methods=("statistics",))
        distribution = {"mode_rows": [np.array([15.]*LABEL_SIZE).tolist()], "source": "fixture"}
        values = np.zeros((1, LABEL_SIZE))
        glyph = glyphs["あ"]
        before = quality_signature(curves_from_labels(glyph, values))
        for seed in range(5):
            output, _ = variant(glyph, values, distribution, seed, 2)
            repeated, _ = variant(glyph, values, distribution, seed, 2)
            np.testing.assert_array_equal(output, repeated)
            self.assertEqual(sum(new_quality_issues(before, quality_signature(output)).values()), 0)
        model.update({"variation": distribution, "source": {}})
        profile = {"method": "statistics", "writer": "fixture", "provenance": {}, "population_sha256": "demo"}
        embedding = adapt_writer(model, [], feats, "statistics")
        doc, geometry = assemble_text(kana_text("あカ\nつ"), glyphs, feats, model, profile, embedding, 3, 1, .6, 12)
        self.assertEqual(len(doc["glyphs"]), 3)
        self.assertEqual(doc["glyphs"][-1]["line"], 1)
        self.assertEqual([x["pen_state"] for x in doc["pen_events"][:4]], ["up", "down", "down", "up"])
        self.assertIn(b"data-glyph", document_svg(doc, geometry))
        with self.assertRaises(ValueError):
            kana_text("漢字")

if __name__ == "__main__":
    unittest.main()
