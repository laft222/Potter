import unittest

import numpy as np

from plotter.data import parse_glyph
from plotter.phase2.benchmark import cohort, measures
from plotter.phase2.data import partitions
from plotter.phase2.model import adapt, build_curves, predict, train, variants
from plotter.phase2.output import Generator
from plotter.phase2.structure import FeatureStore, check_change, decompose, form_metrics
from plotter.phase13.letter import compose
from plotter.phase14.pipeline import scene_from_document


def kanji(char, split=0.5):
    center = int(109 * split)
    reference = f"""<svg viewBox="0 0 109 109"
        xmlns:kvg="http://kanjivg.tagaini.net">
      <g id="kvg:StrokePaths_05000"><g id="root" kvg:element="{char}">
       <g id="left" kvg:element="朩" kvg:original="木" kvg:position="left">
         <path id="a-s1" kvg:type="㇐" d="M 12,31 L {center - 4},29"/>
         <path id="a-s2" kvg:type="㇑" d="M {center - 17},18 L {center - 15},86"/>
       </g>
       <g id="other" kvg:element="木" kvg:position="right">
         <path id="a-s3" kvg:type="㇐" d="M {center + 5},43 L 94,43"/>
         <path id="a-s4" kvg:type="㇑" d="M {center + 21},18 L {center + 20},89"/>
       </g>
      </g></g></svg>"""
    return parse_glyph(reference, char, {})


def prepared():
    glyphs = {char: kanji(char, x) for char, x in zip("林森標", (0.46, 0.52, 0.50))}
    store = FeatureStore(glyphs)
    items = [
        (
            c,
            {
                "global": [3, 2, 0, 0, 0, 0],
                "local": np.tile(np.r_[1.0, 0.5], (4, 6)).tolist(),
                "confidence": 1.0,
                "kind": "font_estimated",
            },
        )
        for c in "林森"
    ]
    return glyphs, store, items


class KanjiTests(unittest.TestCase):
    def test_component_alias_preserves_two_distinct_placement_instances(self):
        self.assertEqual(
            decompose(kanji("林")), [("木", "left", (0, 1)), ("木", "right", (2, 3))]
        )

    def test_train_and_holdout_assignments_are_disjoint(self):
        split = partitions("林森標橋松樹桜柳絹線糸文", 27, 3, 4, "林松")
        self.assertLessEqual(set("林松"), set(split["test"]))
        self.assertFalse(set(split["test"]) & set(split["train"]))
        self.assertFalse(set(split["test"]) & set(split["validation"]))
        self.assertEqual(sum(map(len, split.values())), 12)

    def test_unseen_glyph_uses_component_transfer_without_fitted_labels(self):
        glyphs, store, items = prepared()
        model = train(items, store, 29, ("hierarchical", "stroke_stats", "gnn"))
        self.assertNotIn("標", model["train_characters"])
        self.assertEqual(cohort(store("標"), set(model["coverage"])), "parts_seen")
        g, local = predict(model, store("標"), "gnn")
        self.assertEqual(local.shape, (4, 12))
        self.assertGreater(g[0], 2.0)
        profile = adapt(model, [items[0]], store, "hierarchical")
        self.assertEqual(profile["train_characters"], ["林"])
        target, _ = build_curves(glyphs["標"], g, local, "faithful")
        self.assertAlmostEqual(
            measures(target, target, store("標")["parts"])["stroke_chamfer"], 0.0
        )

    def test_seeded_hierarchical_variants_keep_curve_and_crossing_order(self):
        glyphs, store, items = prepared()
        model = train(items, store, 29, ("hierarchical",))
        glyph = glyphs["標"]
        g, local = predict(model, store("標"), "hierarchical")
        base, _ = build_curves(glyph, g, local, "faithful")
        distribution = {
            "global": [[1.1, 0, 0, 0, 0, 0]],
            "component": [[0.5, 0, 0, 0, 0, 0]],
            "stroke": [[0.10, 0] * 6],
        }
        actual, factor = variants(glyph, store("標"), base, distribution, 29, 1, 0.4)
        again, d = variants(glyph, store("標"), base, distribution, 29, 1, 0.4)
        self.assertEqual(factor, d)
        self.assertGreater(factor, 0.0)
        self.assertFalse(
            any(check_change(form_metrics(base), form_metrics(actual)).values())
        )
        for a, b in zip(actual, again, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_unseen_generator_does_not_open_training_fit_in_fitted_mode(self):
        glyphs, store, items = prepared()
        gen = Generator.__new__(Generator)
        gen.glyphs = glyphs
        gen.features = store
        gen.model = train(items, store, 29, ("hierarchical",))
        gen.style = "faithful"
        gen.method = "hierarchical"
        gen.adapter = None
        gen.trained = set(gen.model["train_characters"])
        gen.punctuation = {}
        gen.kana_chars = {}
        gen.use_fitted = True

        class UnreadableFile:
            def __getattribute__(self, name):
                raise AssertionError("The unknown glyph must not load fitted rows")

        gen.plan = UnreadableFile()
        curves, _, method = gen.canonical("標")
        self.assertEqual(method, "hierarchical")
        self.assertEqual(len(curves), 4)

    def test_mixed_document_adapter_preserves_stroke_ids_for_motion(self):
        glyph = kanji("林")
        path = [s.cubics for s in glyph.strokes]
        model = {
            "characters": {},
            "writer": "fixture",
            "writer_provenance": {},
            "source": {},
            "variation": {"source": "fixture"},
        }
        doc, _ = compose(
            "林",
            {"林": glyph},
            model,
            "kanji-hash",
            2,
            0,
            0.0,
            24,
            text_validator=lambda t: t,
            curve_provider=lambda _g, _i: (path, path, 0.0, "fixture"),
        )
        doc["kind"] = "mixed-script-stroke-document"
        out = scene_from_document(doc, 8.0, "kana-hash")
        self.assertEqual(out["kanji_model_sha256"], "kanji-hash")
        self.assertEqual(
            [p["stroke_id"] for p in out["base"]], [s.id for s in glyph.strokes]
        )
