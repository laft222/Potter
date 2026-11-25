import unittest
from pathlib import Path

import numpy as np

from plotter.data import read_json
from plotter.phase22.service import Studio
from plotter.phase24.ocr import box_original, segment, split_transcript
from plotter.phase24.service import ImageStudio


class Phase24Tests(unittest.TestCase):
    def test_segmentation_keeps_accent_with_character_and_respects_vertical_axis(self):
        image = np.zeros((36, 80), dtype=bool)
        image[10:28, 8:26] = True
        image[11:29, 45:68] = True
        image[5:8, 63:67] = True
        h = segment(image, [0, 0, 80, 36], "かが")
        v = segment(image.T, [0, 0, 36, 80], "かが", True)
        self.assertEqual(h[1]["box"], [45, 5, 68, 29])
        self.assertEqual(v[1]["box"], [5, 45, 29, 68])
        self.assertGreater(h[1]["segmentation_confidence"], 0.8)

    def test_line_alignment_keeps_ocr_and_label_correction_separate(self):
        self.assertEqual(
            split_transcript(["明目", "会議", "資料"], "明日会議資料"),
            ["明日", "会議", "資料"],
        )
        prep = {"working_from_original": [[0.5, 0, 2], [0, 0.25, 3], [0, 0, 1]]}
        self.assertEqual(
            box_original([2, 3, 7, 8], prep),
            [[0.0, 0.0], [10.0, 0.0], [10.0, 20.0], [0.0, 20.0]],
        )

    def test_zero_style_and_unknown_generation(self):
        root = Path(__file__).resolve().parents[1]
        archive = root / "runs/phase2.4/profiles/handwriting_011-18.json"
        if not archive.is_file():
            self.skipTest("Phase 2.4 profile is not available")
        model = ImageStudio(Studio(root / "phase21.toml", root / "runs/phase2.4"))
        p = read_json(archive)
        text = "未知の文字を学びます。"
        req = {"text": text, "seed": 22426, "style": 0, "variation": 0}
        normal = model.studio.generate(
            {
                "text": text,
                "seed": 22426,
                "variant": 0,
                "preset": "natural",
                "controls": {"variation": 0, "neatness": 1},
            }
        )["document"]
        self.assertEqual(model.render({**req, "profile": p})["document"], normal)
        trained = model.render({**req, "style": 1, "profile": p})["document"]
        self.assertNotEqual(trained["glyphs"], normal["glyphs"])
        self.assertEqual(trained["glyphs"][0]["training_status"], "unseen_image")
        self.assertEqual(len(trained["pen_events"]), len(normal["pen_events"]))
