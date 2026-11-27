import base64
import json
import re
import unittest
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import numpy as np
from PIL import Image

from plotter.data import Reference
from plotter.phase312.glyphs import Hand, Settings
from plotter.phase312.page import Layout, document
from plotter.studio.project import SCHEMA
from plotter.studio.server import Jobs
from plotter.studio.service import Service

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/kanjivg.zip"


def noop(*_):
    return None


def stroke(points, component="", part=0):
    return {"cubics": [points], "component": component, "part": part}


@unittest.skipUnless(REFERENCE.is_file(), "run plotter-studio prepare")
class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = Service(ROOT / "phase50.toml")

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def item(self, text, **settings):
        return self.service.normalize({"text": text, "settings": settings})

    def run_job(self, item, operation="preview", page=0):
        return self.service.run(item, page, operation, noop, noop)

    def pages(self, item):
        return self.service.pages(self.service.normalize(item), noop)[1][0]

    def test_phase312_shape_geometry_is_preserved_at_neutral_settings(self):
        text = "青い空の下で、林を歩く。"
        cfg = self.item(text, size=10, parser="off")
        studio = self.pages(cfg)[0]
        with Reference(REFERENCE) as ref:
            phase = document(
                Hand(ref, "fluent", Settings()), text, Layout(parser="off")
            )
        for old, new in zip(phase["glyphs"], studio["glyphs"], strict=True):
            self.assertEqual(old["character"], new["character"])
            for u, v in zip(old["strokes"], new["strokes"], strict=True):
                a = np.asarray(u["cubics"])
                b = np.asarray(v["cubics"])
                np.testing.assert_allclose(a - a[0, 0], b - b[0, 0], atol=0.00006)

    def test_flow_pagination_vertical_numeric_seed_and_conditioned_spacing(self):
        text = "ここからは、川の向こうへ行きます。\n" * 37
        item = self.item(
            text,
            paper="postcard",
            direction="vertical",
            size=10,
            variation=0.16,
            seed=70,
        )
        pages = self.pages(item)
        self.assertGreater(len(pages), 2)
        rendered = [g for d in pages for g in d["glyphs"]]
        self.assertEqual(
            "".join(g["character"] for g in rendered), text.replace("\n", "")
        )
        self.assertEqual(rendered[0]["index"], 0)
        self.assertTrue(any(g["line"] > 1 for g in pages[0]["glyphs"]))
        first, second = [
            next(g for g in pages[0]["glyphs"] if g["line"] == line) for line in (1, 2)
        ]
        self.assertGreater(first["box_mm"][0], second["box_mm"][0])
        self.assertEqual(pages, self.pages(item))
        changed = deepcopy(item)
        changed["settings"]["seed"] = 71
        self.assertNotEqual(
            rendered[0]["strokes"], self.pages(changed)[0]["glyphs"][0]["strokes"]
        )
        base = self.item("駅から港へ出ます。", parser="light", phrase_gap=0)
        spaced = self.item("駅から港へ出ます。", parser="light", phrase_gap=3)
        self.assertGreater(
            self.pages(spaced)[0]["glyphs"][-1]["box_mm"][0],
            self.pages(base)[0]["glyphs"][-1]["box_mm"][0],
        )

    def test_cache_reuses_motion_when_only_the_pen_or_paper_changes(self):
        item = self.item("林のほとり。", style="quick")
        first = self.run_job(item)
        second = self.run_job(item)
        self.assertTrue(all(second["cache"].values()))
        ink_changed = deepcopy(item)
        ink_changed["settings"].update(pen="gel", color="#29425f")
        painted = self.run_job(ink_changed)
        self.assertTrue(painted["cache"]["layout"] and painted["cache"]["motion"])
        self.assertFalse(painted["cache"]["film"])
        self.assertEqual(first["track"], painted["track"])
        self.assertNotEqual(first["image"], painted["image"])
        timed = deepcopy(ink_changed)
        timed["settings"].update(draw_speed=37, pressure=1.30, stop=1.1)
        tuning = self.run_job(timed)
        self.assertTrue(tuning["cache"]["layout"])
        self.assertFalse(tuning["cache"]["motion"])
        self.assertEqual(
            tuning["track"]["centerline_sha256"], first["track"]["centerline_sha256"]
        )
        self.assertGreater(tuning["summary"]["seconds"], first["summary"]["seconds"])
        edited = deepcopy(timed)
        edited["settings"]["slant"] = 12
        self.assertNotEqual(
            self.run_job(edited)["track"]["centerline_sha256"],
            tuning["track"]["centerline_sha256"],
        )

    def test_nonempty_warning_can_be_repaired_and_review_is_ranked(self):
        item = self.item("森林🙂森。")
        first = self.run_job(item)
        self.assertTrue(
            any(
                w["code"] == "unsupported" and w["index"] == 2
                for w in first["warnings"]
            )
        )
        a = stroke([[18, 15], [30, 39], [58, 57], [76, 83]], "例")
        item["occurrences"]["2"] = {"character": "🙂", "strokes": [a, a]}
        rep = self.run_job(item)
        self.assertEqual(rep["document"]["glyphs"][2]["source"], "edited")
        self.assertFalse(any(w["code"] == "unsupported" for w in rep["warnings"]))
        self.assertTrue(
            any(w["code"] == "duplicate" and w["index"] == 2 for w in rep["warnings"])
        )
        item["library"]["森"] = {"alt": "reference"}
        item["occurrences"]["1"] = {"character": "林", "strokes": []}
        rep = self.run_job(item)
        self.assertEqual(
            [g["alt"] for g in rep["document"]["glyphs"] if g["character"] == "森"],
            ["reference"] * 2,
        )
        self.assertTrue(
            any(
                w["code"] == "missing-part" and w["index"] == 1 for w in rep["warnings"]
            )
        )
        self.assertTrue(any(w["code"] == "alternative" for w in rep["warnings"]))

    def test_roundtrip_projects_exports_paper_background_and_legacy(self):
        item = self.item(
            "早く河口へ。\n\n\n\n森です。",
            paper="custom",
            width=74.5,
            height=91.3,
            size=12,
        )
        buf = BytesIO()
        Image.new("RGB", (10, 10), "#f1ecde").save(buf, format="PNG")
        item["background"] = (
            "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        )
        fmt = ("project", "motion", "glyph", "film", "svg", "png", "pdf")
        out = {tag: self.run_job(item, tag)[0] for tag in fmt}
        saved = json.loads(out["project"])
        self.assertEqual(saved["schema"], SCHEMA)
        self.assertEqual(self.service.load(saved)["project"], saved)
        self.assertEqual(
            json.loads(out["motion"])["motion_sha256"],
            json.loads(out["film"])["source_motion_sha256"],
        )
        self.assertIn(b'width="74.5mm" height="91.3mm"', out["svg"])
        self.assertIn(b"data-order=", out["svg"])
        self.assertTrue(json.loads(out["glyph"])["pen_sequences"])
        with Image.open(BytesIO(out["png"])) as image:
            self.assertEqual(image.getpixel((0, 0)), (241, 236, 222))
            self.assertEqual(image.size, (528, 647))
        boxes = re.findall(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", out["pdf"])
        self.assertGreater(len(boxes), 1)
        self.assertAlmostEqual(float(boxes[0][0]) * 25.4 / 72, 74.5, places=4)
        self.assertAlmostEqual(float(boxes[0][1]) * 25.4 / 72, 91.3, places=4)
        raw = json.loads(
            (ROOT / "docs/phase4.0-results/motion-example.json").read_text()
        )
        loaded = self.service.load(raw)["project"]
        self.assertEqual(loaded["text"], raw["text"])
        self.assertEqual(len(loaded["occurrences"]), len(raw["glyphs"]))
        self.assertEqual(self.pages(loaded)[0]["glyphs"][0]["source"], "edited")

    def test_blank_and_invalid_configuration(self):
        blank = self.run_job(self.item(" "))
        self.assertFalse(blank["track"]["events"])
        self.assertEqual(blank["summary"]["seconds"], 0)
        for invalid in (
            {"width_mm": float("nan")},
            {"left": 94, "right": 94},
            {"size": "9"},
            {"pressure": 1e50},
        ):
            with self.assertRaises(ValueError):
                self.item("字", **invalid)
        broken = self.item("字")
        broken["occurrences"]["0"] = {
            "character": "字",
            "strokes": [
                {
                    "cubics": [
                        [[0, 0], [0, 1], [0, 2], [0, 3]],
                        [[1, 0], [2, 1], [3, 2], [4, 3]],
                    ]
                }
            ],
        }
        with self.assertRaises(ValueError):
            self.run_job(broken)

    @unittest.skipUnless(
        (ROOT / "data/studio-ocr/jpn.traineddata").is_file(), "optional OCR model"
    )
    def test_optional_ocr_is_separate(self):
        item = self.item("明日は早く起きます。")
        score = self.run_job(item, "ocr")
        self.assertIn("Tesseract", score["recognizer"])
        self.assertGreaterEqual(score["cer"], 0)
        self.assertIn("text", score)


class JobsTests(unittest.TestCase):
    def test_cancel_background_job_and_consume_result_once(self):
        class Slow:
            def __init__(self):
                self.config = {"workers": 1}
                self.started = Event()

            def run(self, project, page, operation, report, check):
                report(30, "test")
                self.started.set()
                while project["wait"]:
                    check()
                    sleep(0.01)
                return b"file", "text/plain", "example.txt"

        service = Slow()
        jobs = Jobs(service)
        try:
            job = jobs.submit({"project": {"wait": True}})
            self.assertTrue(service.started.wait(2))
            jobs.get(job.id, cancel=True)
            timeout = monotonic() + 2
            while jobs.get(job.id)[0]["state"] != "cancelled" and monotonic() < timeout:
                sleep(0.01)
            self.assertEqual(jobs.get(job.id)[0]["state"], "cancelled")
            short = jobs.submit({"project": {"wait": False}})
            while jobs.get(short.id)[0]["state"] != "done" and monotonic() < timeout:
                sleep(0.01)
            self.assertEqual(jobs.take(short.id)[0], b"file")
            self.assertIsNone(jobs.take(short.id))
        finally:
            jobs.close()


if __name__ == "__main__":
    unittest.main()
