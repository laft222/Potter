import json
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from plotter.phase23.geometry import polyline
from plotter.phase27.corpus import Study, frame
from plotter.phase27.service import Workshop, sequence
from plotter.phase27.shape import centered, family, ink_refit, visible_frame
from plotter.stroke_metrics import chamfer


class MethodTests(unittest.TestCase):
    def test_uniform_normalization_preserves_shape(self):
        shape = [polyline(np.array([[5, 4], [8, 19], [14, 21], [19, 17]], float))]
        moved = centered([p * 3.1 + [55, 42] for p in shape])
        self.assertLess(
            chamfer(cdist(visible_frame(moved), visible_frame(shape))), 1e-9
        )
        self.assertEqual(family("で"), "て")

    def test_reestimate_follows_observed_off_axis_ink(self):
        p = polyline([[2.0, 8.0], [22.0, 8.0], [36.0, 8.0]])
        skeleton = np.column_stack(
            (np.linspace(2.0, 36.0, 46), np.linspace(11.0, 13.0, 46))
        )
        new = ink_refit([p], skeleton)
        self.assertGreater(new[0][0, 0, 1], p[0, 0, 1])
        np.testing.assert_allclose(new[0][:-1, 3], new[0][1:, 0])
        self.assertEqual(
            sequence("木 森\nあ", 24), [("木", 0, 0), ("森", 0, 2), ("あ", 1, 0)]
        )


@unittest.skipUnless(
    Path("runs/phase2.7/model.json").is_file(), "requires Phase 2.7 fitted artifacts"
)
class WorkshopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workshop = Workshop(Study())

    def test_split_and_original_inverse_frame(self):
        w = self.workshop
        data = w.scope("strict")["support"]
        held = set(w.model["fit_holdout_families"])
        self.assertFalse(held & {family(r["character"]) for r in data})
        self.assertFalse(
            {r["writer"] for r in data}
            & {k for k, v in w.paper.items() if v["role"] == "test"}
        )
        scale, offset = frame(data[0])
        np.testing.assert_allclose(scale, data[0]["page_scale"])
        np.testing.assert_allclose(offset, data[0]["page_offset"])

    def test_observed_recombined_and_hybrid_return_independent_documents(self):
        w = self.workshop
        scope = w.scope("seen")
        item = next(iter(scope["examples"].by_char))
        request = {
            "text": item + "感謝。",
            "method": "b",
            "seed": 94,
            "variation": 0.35,
        }
        b = w.render(request)
        self.assertEqual(b, w.render(request))
        self.assertEqual(b["glyphs"][0]["phase27"]["route"], "observed")
        a = w.render({**request, "method": "a"})
        d = w.render({**request, "method": "d", "direction": "vertical"})
        self.assertNotEqual(a["glyphs"][0]["strokes"], b["glyphs"][0]["strokes"])
        self.assertEqual(d["coordinate_system"]["writing_direction"], "vertical")
        self.assertTrue(d["phase27"]["spacing"])
        for doc in (a, b, d):
            json.dumps(doc, allow_nan=False)
            tr = {
                (g["glyph_index"], s["stroke_id"]): s
                for g in doc["glyphs"]
                for s in g["strokes"]
            }
            for e in doc["pen_events"]:
                if "position" in e:
                    s = tr[e["glyph_index"], e["stroke_id"]]
                    self.assertEqual(
                        e["position"], s["end" if e["action"] == "lift" else "start"]
                    )

    def test_direct_trajectory_keeps_changed_stroke_counts(self):
        w = self.workshop
        ref = w.composer.glyphs["森"]
        self.assertGreater(len(ref.strokes), 2)
        single = polyline([[0, 0], [30, 30], [60, 20]]).tolist()
        raw = {
            "curves": [single],
            "tokens": [[0, 0, 1, 0, 0]],
            "adaptation": {"eos": True},
        }
        a, tag = w.glyph("森", "c", w.scope("strict"), raw=raw)
        self.assertEqual(len(a), 1)
        self.assertEqual(tag["route"], "direct_trajectory")
