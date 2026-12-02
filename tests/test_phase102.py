import json
import unittest

import numpy as np
from pathlib import Path

from plotter.phase102.engine import marks_clear
from plotter.phase25.common import variant_of
from plotter.studio.service import Service


ROOT = Path(__file__).resolve().parents[1]


def noop(*_):
    pass


@unittest.skipUnless((ROOT / "data/kanjivg.zip").is_file(), "run plotter-studio prepare")
class LegacyStudioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.studio = Service(ROOT / "phase50.toml")
        cls.engine = cls.studio.shapers["phase102"]

    @classmethod
    def tearDownClass(cls):
        cls.studio.close()

    def profile(self, name, value):
        return {
            "schema": "potter-writer-observations/1",
            "source": {"name": name, "license": "test data", "labels": "test",
                       "image_sha256": ("1" if value < 0 else "2") * 64,
                       "reference_sha256": self.engine.reference.source["archive_sha256"]},
            "samples": [{"character": c, "confidence": 0.8,
                         "global": [value, 0, 0, 0, 0, 0],
                         "local": [[0] * 12] * len(self.engine.glyphs[c].strokes)}
                        for c in "川水木"],
            "gap": 0.29,
        }

    def item(self, **settings):
        return {
            "text": "川林がぱ。", "writer_profiles": [self.profile("A", -6), self.profile("B", 6)],
            "settings": {"glyph_engine": "phase102", "layout_mode": "fixed", "legacy_method": "transfer",
                         "legacy_guard": 0, **settings},
        }

    def glyphs(self, item):
        normalized = self.studio.normalize(item)
        return self.studio.pages(normalized, noop)[1][0][0]["glyphs"]

    def test_writer_composition_rules_and_reproducible_roundtrip(self):
        a = self.item()
        primary = self.glyphs(a)
        other = self.glyphs(self.item(legacy_shape_writer="1"))
        self.assertNotEqual(primary[0]["local"], other[0]["local"])
        self.assertEqual(other[0]["source_study"]["personal_sources"], {"shape": "2" * 64, "space": "1" * 64})
        self.assertEqual(primary[1]["placement"]["origin_mm"], other[1]["placement"]["origin_mm"])
        component = next(iter(primary[1]["source_study"]["components"]))
        b = {**a, "writer_rules": {"林": {"parts": {component: "baseline"}}}}
        reduced = self.glyphs(b)
        self.assertNotEqual(primary[1]["local"], reduced[1]["local"])
        saved, *_ = self.studio.run(b, 0, "project", noop, noop)
        result = self.studio.load(json.loads(saved))
        self.assertEqual(result["notice"], "")
        self.assertEqual(result["project"]["writer_rules"], b["writer_rules"])
        self.assertEqual(len(result["project"]["writer_profiles"]), 2)

    def test_spacing_marks_and_rejected_profile(self):
        a = self.glyphs(self.item())
        b = self.glyphs(self.item(legacy_gap=1))
        self.assertNotEqual(a[1]["placement"]["origin_mm"], b[1]["placement"]["origin_mm"])
        self.assertEqual(a[1]["local"], b[1]["local"])
        for glyph in a[2:4]:
            split = variant_of(glyph["character"], self.engine.glyphs)
            self.assertIsNotNone(split)
            self.assertTrue(marks_clear([np.asarray(s["cubics"]) for s in glyph["local"]], split[2]))
        invalid = self.item()
        invalid["writer_profiles"][0]["samples"][0]["local"] = [[0]]
        with self.assertRaisesRegex(ValueError, "変位"):
            self.studio.normalize(invalid)
