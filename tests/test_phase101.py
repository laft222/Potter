import json
import unittest

import numpy as np

import test_studio as fixture
from test_studio import noop


@unittest.skipUnless(fixture.REFERENCE.is_file(), "run plotter-studio prepare")
class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = fixture.Service(fixture.ROOT / "phase50.toml")

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def run_job(self, item, operation):
        return self.service.run(item, 0, operation, noop, noop)

    def test_research_import_keeps_direction_stroke_order_and_attribution(self):
        paths = [
            [[10, 20], [15, 18], [20, 17], [28, 14]],
            [[12, 29], [14, 21], [14, 17], [15, 11]],
        ]
        source = {
            "kind": "mixed-script-stroke-document",
            "text": "十\n十",
            "coordinate_system": {"writing_direction": "vertical", "cell": 109},
            "source": {"name": "Example", "license": "CC0"},
            "writer_provenance": {"kind": "handwriting_image_inferred", "usage": "research"},
            "component_groups": {"十": [{"element": "十", "stroke_indexes": [0, 1]}]},
            "glyphs": [{
                "character": "十",
                "strokes": [{"stroke_order": i + 1, "curve_parameters": {"segments": [paths[i]]}}
                            for i in (1, 0)],
            }] * 2,
        }
        item = self.service.load({"document": source})["project"]
        self.assertEqual(item["settings"]["direction"], "vertical")
        self.assertEqual(set(item["occurrences"]), {"0", "2"})
        a, b = item["occurrences"]["0"]["strokes"]
        self.assertEqual(a["component"], "十")
        self.assertEqual(a["part"], b["part"])
        self.assertTrue(np.allclose(
            np.diff([a["cubics"][0], b["cubics"][0]], axis=1),
            np.diff(paths, axis=1) * (100 / 109), atol=1e-5))
        self.assertEqual(item["imported_glyphs"]["trajectory_origin"], "handwriting_image_inferred")
        self.assertIn(item["imported_glyphs"], item["sources"])
        self.assertEqual(self.service.load(item), {"project": item, "notice": ""})
        svg, *_ = self.run_job(item, "svg")
        self.assertIn(b"<metadata>CC0 research</metadata>", svg)
        glyph_json, *_ = self.run_job(item, "glyph")
        self.assertEqual(json.loads(glyph_json)["imported_glyphs"], item["imported_glyphs"])
        comparison = self.run_job(item, "compare-import")
        self.assertNotEqual(*(row["centerline_sha256"] for row in comparison["renders"]))
        source["glyphs"][0]["strokes"][0]["stroke_order"] = 1
        with self.assertRaisesRegex(ValueError, "筆順"):
            self.service.load(source)

    def test_compare_preset_keeps_paper_and_edits(self):
        item = self.service.normalize({
            "text": "十を描きます。", "settings": {"paper": "A5", "draw_speed": 57},
            "occurrences": {"0": {"character": "十", "strokes": [{
                "cubics": [[[15, 30], [30, 29], [50, 31], [74, 30]]],
            }]}},
        })
        candidate = {
            "name": "速い運筆",
            "settings": {"draw_speed": 90, "paper": "postcard", "size": 30, "direction": "vertical"},
        }
        result = self.service.run({"document": item, "preset": candidate}, 0, "compare-preset", noop, noop)
        original, faster = result["renders"]
        self.assertEqual(faster["label"], "速い運筆")
        self.assertEqual(original["centerline_sha256"], faster["centerline_sha256"])
        self.assertNotEqual(original["seconds"], faster["seconds"])
        self.assertEqual(item["settings"]["draw_speed"], 57)
        candidate["settings"]["draw_speed"] = 999
        with self.assertRaisesRegex(ValueError, "draw_speed"):
            self.service.run({"document": item, "preset": candidate}, 0, "compare-preset", noop, noop)
