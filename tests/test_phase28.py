import json
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from plotter.phase2.data import read_pack
from plotter.phase28.corpus import Study, crop_review
from plotter.phase28.tree import place

TORCH_AVAILABLE = find_spec("torch") is not None
if TORCH_AVAILABLE:
    from plotter.phase28.graph import graph_edges
    from plotter.phase28.inference import integrity, signature
    from plotter.phase28.service import Documents


@unittest.skipUnless(
    TORCH_AVAILABLE and Path("runs/phase2.8/model.json.gz").is_file(),
    "requires PyTorch and Phase 2.8 fitted artifacts",
)
class Phase28Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = Study()
        cls.engine = Documents(cls.study)

    def test_nested_components_preserve_stroke_identity(self):
        structure = self.engine.structure("謝")
        nodes = structure["nodes"]
        speech, shoot, body, inch = (
            next(i for i, n in enumerate(nodes) if n.element == part)
            for part in ("言", "射", "身", "寸")
        )
        self.assertEqual(
            [nodes[i].parent for i in (speech, shoot, body, inch)], [0, 0, shoot, shoot]
        )
        leaf = [n.indexes[0] for n in nodes if n.kind == "stroke"]
        self.assertEqual(leaf, list(range(len(leaf))))
        forest = [n for n in self.engine.structure("森")["nodes"] if n.element == "木"]
        self.assertEqual(len({n.indexes for n in forest}), 3)
        self.assertEqual({edge[2] for edge in graph_edges(structure)}, set(range(6)))

    def test_layout_is_relative_to_parent(self):
        structure = self.engine.structure("謝")
        boxes, nodes = structure["boxes"], structure["nodes"]
        canvas = np.array([[0.0, 0.0], [109.0, 109.0]])
        zero = np.zeros((len(nodes), 4))
        expected = place(canvas, nodes, boxes, zero)
        moved = zero.copy()
        moved[0, :2] = [0.10, -0.07]
        actual = place(canvas, nodes, boxes, moved)
        np.testing.assert_allclose(actual, expected + 109 * moved[0, :2])

    def test_queries_and_audit_never_enter_fit(self):
        out = self.study.out
        fit = self.engine.records
        test = read_pack(out / "test.json.gz")
        split = json.loads((out / "split.json").read_text())
        self.assertFalse({r["writer"] for r in fit} & {r["writer"] for r in test})
        self.assertFalse(set(split["held_characters"]) & {r["character"] for r in fit})
        self.assertFalse({r["sample"] for r in fit} & set(crop_review()["reviewed"]))
        dictionary = read_pack(out / "component-dictionary.json.gz")["entries"]
        by_id = {r["sample"]: r["writer"] for r in fit}
        self.assertTrue(
            all(by_id[row["sample"]] == row["writer"] for row in dictionary)
        )

    def test_method_selection_and_topology_guard(self):
        a, _ = self.engine.glyph("木", "a")
        auto, trace = self.engine.glyph("木", "auto")
        self.assertEqual(trace["selected"], "a")
        for first, second in zip(a, auto, strict=True):
            np.testing.assert_array_equal(first, second)
        for char in "謝機議":
            base, _ = self.engine.glyph(char, "a")
            result, note = self.engine.glyph(char, "f")
            real = signature(
                [stroke.cubics for stroke in self.engine.gen.glyphs[char].strokes]
            )
            self.assertLessEqual(
                integrity(real, signature(result)), integrity(real, signature(base))
            )
            self.assertTrue(0.0 <= note["retained_fraction"] <= 1.0)
            graph, _ = self.engine.glyph(char, "e")
            self.assertEqual(len(base), len(graph))
            self.assertTrue(
                any(not np.array_equal(x, y) for x, y in zip(base, graph, strict=True))
            )

    def test_mixed_documents_preserve_kana_pen_order_and_motion(self):
        request = {
            "text": "謝した。",
            "method": "d",
            "variation": 0.28,
            "seed": 10,
            "direction": "vertical",
        }
        generate = self.engine.render
        doc = generate(request)
        self.assertEqual(doc, generate(request))
        self.assertNotEqual(
            doc["glyphs"][0]["strokes"],
            generate({**request, "variation": 0.0})["glyphs"][0]["strokes"],
        )
        self.assertIn("phase27", doc["glyphs"][1])
        self.assertEqual(doc["coordinate_system"]["writing_direction"], "vertical")
        json.dumps(doc, allow_nan=False)
        timings = self.study.studio.motion(doc, self.engine.gen, ("gesture", "a1"))
        self.assertEqual(set(timings), {"gesture", "a1"})
        self.assertTrue(all(t["timeline"] for t in timings.values()))
