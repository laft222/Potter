import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from plotter.data import Reference
from plotter.phase70.hand import Hand, guards
from plotter.phase70.structure import components
from plotter.phase312.glyphs import Hand as Baseline
from plotter.phase312.glyphs import Settings
from plotter.studio.service import Service, fingerprint

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/kanjivg.zip"


def noop(*_):
    return None


@unittest.skipUnless(REFERENCE.is_file(), "run plotter-studio prepare")
class Phase70Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = Service(ROOT / "phase50.toml")
        cls.reference = Reference(REFERENCE)
        cls.hand = Hand(cls.reference, "fluent", Settings(), held_characters="渓棟諭")

    @classmethod
    def tearDownClass(cls):
        cls.reference.close()
        cls.service.close()

    def test_repeated_roles_and_order_remain_distinct(self):
        ref = self.reference.read("森")
        graph = components(ref, tuple(s.cubics / 1.09 for s in ref.strokes))
        wood = [n for n in graph if n.name == "木"]
        self.assertEqual(len(wood), 3)
        self.assertEqual(len(set().union(*(set(n.indices) for n in wood))), 12)
        self.assertEqual(wood[0].role, "top")
        glyph, traces = self.hand.plan("森", "learned", True)
        self.assertEqual(len(glyph.curves), 12)
        self.assertEqual(len([x for x in traces if x.component == "木"]), 3)
        self.assertFalse(np.allclose(glyph.curves[0], ref.strokes[0].cubics[:1] / 1.09))
        self.assertEqual(self.hand.glyph("鬱").curves[0].shape[1:], (4, 2))

    def test_medoid_motion_held_characters_and_unchanged_engine(self):
        medoids, corpus = self.hand.motions
        self.assertGreater(len(medoids), 2)
        self.assertTrue(set("渓棟諭").isdisjoint(corpus))
        self.assertTrue({x.character for x in medoids.values()}.issubset(corpus))
        baseline = Baseline(self.reference, "neat", Settings())
        neutral = Hand(self.reference, "neat", Settings())
        for a, b in zip(
            baseline.glyph("森").curves, neutral.glyph("森").curves, strict=True
        ):
            np.testing.assert_array_equal(a, b)

    def test_roof_dot_keeps_contact_on_previously_flagged_hosts(self):
        from plotter.phase70.audit import geometry

        for char in "安宇宗宅富":
            with self.subTest(char=char):
                ref = tuple(s.cubics / 1.09 for s in self.reference.read(char).strokes)
                result = geometry(self.hand.glyph(char).curves, ref)
                self.assertEqual(result["lost_contacts"], 0)

    def test_guard_catches_false_contact(self):
        a = np.array([[[0, 2], [3, 2], [7, 2], [10, 2]]])
        b = a + [0, 6]
        self.assertEqual(guards((a,), (a + [0, 6],), [b[0]]), "host-contact")
        self.assertEqual(guards((a,), (a,), [b[0]]), "")

    def test_reported_provenance_and_legacy_project(self):
        item = self.service.normalize({"text": "海と森。"})
        legacy = deepcopy(item)
        legacy["settings"].pop("glyph_engine")
        raw = dict(legacy, reproduction_sha256=fingerprint(legacy))
        result = self.service.load(raw)
        self.assertEqual(result["notice"], "")
        self.assertEqual(result["project"]["settings"]["glyph_engine"], "phase312")

        difference = self.service.run(item, 0, "compare", noop, noop)
        self.assertEqual(
            [r["engine"] for r in difference["renders"]], ["phase312", "phase70", "phase80"]
        )
        self.assertNotEqual(*(r["image"] for r in difference["renders"][:2]))
        cfg = item["settings"]
        cfg["glyph_engine"] = "phase70"
        self.assertEqual(
            self.service.stamp(item)["engine"]["shaping"], "phase7.0-studio/1"
        )
        preview = self.service.run(item, 0, "preview", noop, noop)
        self.assertTrue(preview["track"]["events"])
        self.assertIn("component_decisions", preview["document"]["glyphs"][0])

    def test_transfer_is_explicit_and_respects_roles(self):
        item = self.service.normalize(
            {
                "text": "海・湖・陸・海",
                "settings": {"glyph_engine": "phase70"},
            }
        )
        doc = self.service.pages(item, noop)[1][0][0]
        source = doc["glyphs"][0]
        part = next(
            i for i, node in enumerate(source["components"]) if node["name"] == "氵"
        )
        strokes = [
            {"component": s["component"], "part": s["part"], "cubics": s["cubics"]}
            for s in source["local"]
        ]
        request = {
            "index": source["index"],
            "part": part,
            "edit": {"strokes": deepcopy(strokes)},
        }
        for row in request["edit"]["strokes"]:
            if row["part"] == part:
                row["cubics"] = (np.asarray(row["cubics"]) + [0.4, 0]).tolist()
        output = self.service.run(
            {"document": item, "transfer": request}, 0, "component", noop, noop
        )
        self.assertEqual(output["component"], "氵")
        self.assertEqual([x["character"] for x in output["candidates"]], ["湖"])
        self.assertEqual(item["occurrences"], {})
        output = self.service.run(
            {
                "document": item,
                "plotter": {
                    "profile": self.service.plotter_profile.data(),
                    "target": "simulation",
                },
            },
            0,
            "plotter",
            noop,
            noop,
        )
        self.assertFalse(output["jobs"][0]["verification"]["release_allowed"])
        self.assertIn(".simulation.gcode", output["jobs"][0]["filename"])


if __name__ == "__main__":
    unittest.main()
