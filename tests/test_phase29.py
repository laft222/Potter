import json
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

TORCH = find_spec("torch") is not None
if TORCH:
    from plotter.phase28.inference import integrity, signature
    from plotter.phase29.corpus import Study
    from plotter.phase29.inference import Documents
    from plotter.phase29.layout import allocate, context, plan


@unittest.skipUnless(TORCH, "requires PyTorch")
class AllocationTests(unittest.TestCase):
    def test_siblings_share_the_parent_axis(self):
        proposed = np.array([[[0.02, 0.03], [0.66, 0.9]], [[0.42, 0.11], [0.97, 0.8]]])
        solved = allocate(proposed, 0, [0, 1])
        np.testing.assert_allclose(solved[:, :, 1], proposed[:, :, 1])
        self.assertGreater(solved[1, 0, 0], solved[0, 0, 0])
        self.assertLessEqual(solved[1, 1, 0], 1.0)
        self.assertLess(solved[0, 1, 0] - solved[1, 0, 0], 0.091)


@unittest.skipUnless(
    TORCH and Path("runs/phase2.9/model.json.gz").is_file(),
    "requires Phase 2.9 fitted artifacts",
)
class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Documents(Study())

    def test_population_support_and_queries_are_separate(self):
        e = self.engine
        groups = json.loads((e.study.out / "split.json").read_text())["samples"]
        train = groups["fit"]
        self.assertFalse(
            {r["writer"] for r in train} & {r["writer"] for r in groups["test"]}
        )
        self.assertFalse(
            {r["character"] for r in groups["test_support"]}
            & {r["character"] for r in groups["test"]}
        )
        self.assertFalse(
            {r["page"] for r in groups["test_support"]}
            & {r["page"] for r in groups["test"]}
        )
        bank = e.bank("jawild_8")
        self.assertFalse(
            any(m["writer"] == "jawild_3" for v in bank.named.values() for m in v)
        )
        self.assertTrue(
            any(m["writer"] == "jawild_8" for v in bank.named.values() for m in v)
        )

    def test_zero_anchor_uses_structure_and_training_poses(self):
        e = self.engine
        t = e.structure("森")
        descriptor = context(t)
        model, effect = e.model["population"], e.model["writer_pose"]
        before = plan(t, descriptor, model, effect, "jawild_8", None, 0.0)
        shifted = t["boxes"] * [1.3, 0.7] + [10, -5]
        after = plan(t, descriptor, model, effect, "jawild_8", shifted, 0.0)
        np.testing.assert_array_equal(before, after)
        self.assertFalse(
            np.array_equal(
                before, plan(t, descriptor, model, effect, "jawild_8", t["boxes"], 1.0)
            )
        )
        for i, n in enumerate(t["nodes"][1:], 1):
            self.assertTrue(np.all(before[i, 0] >= before[n.parent, 0] - 1e-7))
            self.assertTrue(np.all(before[i, 1] <= before[n.parent, 1] + 1e-7))

    def test_component_donor_never_uses_the_target_glyph(self):
        e = self.engine
        doc = e.inspect("議", "e", "jawild_8", {"anchor": 0, "policy": "conditional"})
        trace = [x["provenance"] for x in doc["nodes"] if x["provenance"].get("sample")]
        self.assertGreater(len(trace), 0)
        self.assertTrue(all(x["character"] != "議" for x in trace))
        self.assertTrue(all(x["policy"] == "conditional" for x in trace))
        self.assertEqual(doc["document"]["phase29"]["anchor"], 0)

    def test_hybrid_keeps_topology_and_reuses_motion_and_kana(self):
        e = self.engine
        ref = signature([s.cubics for s in e.gen.glyphs["議"].strokes])
        a, _ = e.glyph("議", "a", "jawild_8")
        f, _ = e.glyph("議", "f", "jawild_8")
        self.assertLessEqual(integrity(ref, signature(f)), integrity(ref, signature(a)))
        doc = e.render(
            {
                "text": "議です。",
                "method": "e",
                "direction": "vertical",
                "variation": 0.2,
            }
        )
        self.assertIn("phase29", doc["glyphs"][0])
        self.assertIn("phase27", doc["glyphs"][1])
        self.assertTrue(
            e.study.studio.motion(doc, e.gen, ("gesture",))["gesture"]["timeline"]
        )
