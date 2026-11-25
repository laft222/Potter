import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

from plotter.data import read_json
from plotter.phase22.render import pure_svg
from plotter.phase22.service import Studio

NS = {"s": "http://www.w3.org/2000/svg"}


class Phase22Tests(unittest.TestCase):
    def test_pure_svg_is_opaque_black_vector_on_white(self):
        doc = {
            "coordinate_system": {"size": [109, 109]},
            "glyphs": [
                {
                    "glyph_index": 0,
                    "strokes": [
                        {
                            "stroke_id": "order-1",
                            "curve_parameters": {
                                "segments": [[[10, 11], [20, 22], [30, 33], [40, 44]]]
                            },
                        }
                    ],
                }
            ],
        }
        svg = ElementTree.fromstring(pure_svg(doc))
        self.assertEqual(svg.find("s:rect", NS).get("fill"), "#ffffff")
        track = svg.find("s:path", NS)
        self.assertEqual(track.get("stroke"), "#000000")
        self.assertEqual(track.get("stroke-width"), "3.2")
        self.assertEqual(
            track.get("d"),
            "M 10.000000,11.000000 C 20.000000,22.000000 30.000000,33.000000 40.000000,44.000000",
        )
        self.assertIsNone(track.get("opacity"))
        for tag in ("image", "text", "filter", "linearGradient"):
            self.assertIsNone(svg.find(f".//s:{tag}", NS))

    def test_input_rejects_path_and_bad_control(self):
        studio = object.__new__(Studio)
        studio.seed = 0
        studio.presets = {"natural": None}
        with self.assertRaises(ValueError):
            studio.generator("../../data")
        with patch.object(studio, "generator", return_value=object()):
            with self.assertRaises(ValueError):
                studio.request({"text": "感", "controls": {"seed": 100}})

    def test_frozen_coordinates_and_isolated_evaluation(self):
        path = Path(__file__).resolve().parents[1]
        archive = path / "runs/phase2.1/letter/natural/uniform.json"
        if not (archive.is_file() and (path / "data/kanjivg.zip").is_file()):
            self.skipTest("Phase 2.1 assets unavailable")
        studio = Studio(path / "phase21.toml", path / "runs/phase2.2")
        expected = read_json(archive)
        request = {k: expected[k] for k in ("text", "seed", "variant")}
        actual = studio.generate(request)["document"]
        self.assertEqual(expected["glyphs"], actual["glyphs"])
        self.assertEqual(expected["model_sha256"], actual["model_sha256"])
        info = studio.few_information()
        self.assertEqual(len(info["training"]), 50)
        self.assertNotIn("感", info["training"])
        with patch(
            "plotter.phase22.service.read_pack",
            side_effect=AssertionError("Forbidden evaluation read"),
        ):
            actual = studio.generate({"text": "感", "model": "few", "variant": 0})[
                "document"
            ]
        self.assertNotEqual(actual["glyphs"][0]["training_status"], "seen")
        eval_only = studio.evaluation_reference("感")
        self.assertEqual(
            eval_only["evaluation"]["glyphs"][0]["training_status"],
            "評価専用のフォント推定",
        )
