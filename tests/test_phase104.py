import base64
import os
from collections import Counter
from io import BytesIO
from pathlib import Path
import unittest

from PIL import ImageDraw

from plotter.geometry import arc_samples
from plotter.phase104 import GRID, make_plan
from plotter.phase104.sheets import COL_W, draw_page, registration
from plotter.studio.service import Service

ROOT = Path(__file__).resolve().parents[1]


def noop(*_):
    pass


@unittest.skipUnless((ROOT / "data/kanjivg.zip").exists(), "run plotter-studio prepare")
class SheetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = Service(ROOT / "phase50.toml")
        cls.reference = cls.service.reference
        cls.plan = make_plan(cls.reference, 1000)

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def run_operation(self, operation, payload):
        return self.service.run(payload, 0, operation, noop, noop)

    def test_exact_nested_counts_and_separate_heldout(self):
        pages = self.plan["pages"]
        tally = Counter()
        for p in pages[:-1]:
            tally[p["stage"]] += sum(len(row["text"]) for row in p["rows"])
        self.assertEqual(tally, {300: 300, 500: 200, 750: 250, 1000: 250})
        self.assertTrue(pages[-1]["holdout"])
        self.assertTrue(set(pages[-1]["rows"][0]["text"]).isdisjoint(
            "".join(r["text"] for p in pages[:-1] for r in p["rows"])))
        short = make_plan(self.reference, 300)
        self.assertEqual(short["pages"][:-1], [p for p in pages if p["stage"] == 300])
        self.assertEqual(len(make_plan(self.reference, 301)["pages"][-2]["rows"][0]["text"]), 1)
        self.assertGreater(self.plan["stages"][-1]["coverage"]["role"]["covered"],
                           self.plan["stages"][0]["coverage"]["role"]["covered"])
        extra = make_plan(self.reference, 2, "木" * 998)
        self.assertTrue(extra["active"])
        self.assertEqual(sum(len(row["text"]) for row in extra["pages"][0]["rows"]), 2)
        with self.assertRaises(ValueError):
            make_plan(self.reference, 3, "木" * 998)

    def test_print_registration_learning_and_duplicate(self):
        page = self.plan["pages"][0]
        binary, kind, _ = self.run_operation("sheet-pdf", {"pages": [page]})
        self.assertEqual(kind, "application/pdf")
        self.assertIn(b"/Count 2", binary)
        self.assertIn(b"/MediaBox [0 0 595.275591 841.889764]", binary)
        img = draw_page(self.reference, page, False)
        pen = ImageDraw.Draw(img)
        x0, y0, x1, y1 = GRID
        for i, c in enumerate(page["rows"][0]["text"][:6]):
            for stroke in self.reference.read(c).strokes:
                points = arc_samples(stroke.cubics, 26) * 0.55 + [x0 * 6 + i * COL_W * 6 + 14, y0 * 6 + 45]
                pen.line([tuple(p) for p in points], fill="black", width=4)
        fixture = os.environ.get("POTTER_S104_BROWSER_FIXTURE")
        if fixture:
            path = Path(fixture)
            path.parent.mkdir(parents=True, exist_ok=True)
            img.save(path)
        buf = BytesIO()
        img.save(buf, "PNG")
        payload = {"sheet": page, "image": base64.b64encode(buf.getvalue()).decode(),
                   "corners": [[x0/210,y0/297],[x1/210,y0/297],[x1/210,y1/297],[x0/210,y1/297]],
                   "name": "Digital fixture", "license": "KanjiVG CC BY-SA 3.0"}
        audit = self.run_operation("sheet-scan", payload)
        self.assertEqual(len(audit["analysis"]["regions"]), 6)
        self.assertEqual(audit["analysis"]["labels"], "registered_sheet")
        learned = self.run_operation("writer-learn", audit)["profile"]
        self.assertEqual(learned["source"]["sheet"], {"id": page["id"], "stage": 300})
        report = self.run_operation("sheet-coverage", {"profile": learned})
        self.assertEqual(report[0]["accepted"], len(learned["samples"]))
        with self.assertRaisesRegex(ValueError, "登録済み"):
            self.run_operation("writer-learn", audit | {"append_to": learned})
        with self.assertRaisesRegex(ValueError, "学習に登録できません"):
            self.run_operation("sheet-scan", payload | {"sheet": self.plan["pages"][-1]})
        with self.assertRaises(ValueError):
            registration(payload["corners"][::-1], img.size)

    def test_real_release_cannot_reach_machine_backend(self):
        with self.assertRaisesRegex(ValueError, "ロック"):
            self.run_operation("plotter", {"plotter": {"target": "hardware"}})
