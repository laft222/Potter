import json
import unittest
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

import numpy as np

from plotter.phase90.glyphs import teachers
from plotter.phase90.spacing import MODES, learned
from plotter.studio.service import Service, fingerprint

ROOT = Path(__file__).resolve().parents[1]
FOCUS = "ご一緒、一人、一緒に、三日間、川の近く。"


def noop(*_):
    pass


@unittest.skipUnless(
    (ROOT / "data/kanjivg.zip").is_file(), "run plotter-studio prepare"
)
class SpaceStudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = Service(ROOT / "phase50.toml")

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def doc(self, text, **settings):
        return self.service.normalize(
            {
                "text": text,
                "settings": {"glyph_engine": "phase90", "size": 8, "variation": 0}
                | settings,
            }
        )

    def pages(self, item):
        return self.service.pages(self.service.normalize(item), noop)[1][0]

    def run_job(self, item, mode):
        return self.service.run(item, 0, mode, noop, noop)

    def test_vertical_short_ink_keeps_cell_while_clearance_exceeds_baseline(self):
        old, new = [
            self.pages(self.doc(FOCUS, direction="vertical", layout_mode=mode))[0][
                "glyphs"
            ]
            for mode in ("bounds", "integrated")
        ]
        self.assertEqual([g["local"] for g in old], [g["local"] for g in new])
        for index in (1, 4, 7):
            self.assertEqual(new[index]["character"], "一")
            bare_height = new[index]["box_mm"][3] - new[index]["box_mm"][1]
            self.assertLess(bare_height, 0.5)
            meta = new[index]["placement"]
            self.assertGreater(meta["advance_mm"], 6.25)
            before = old[index]["box_mm"][1] - old[index - 1]["box_mm"][3]
            after = new[index]["box_mm"][1] - new[index - 1]["box_mm"][3]
            self.assertGreater(after, before + 1.1)
        self.assertTrue(
            all(
                g["placement"]["next_origin_gap_mm"] > 4
                for g in new
                if g["character"] in "一二三"
            )
        )
        self.assertLess(
            new[1]["placement"]["centroid_mm"][1], new[2]["placement"]["centroid_mm"][1]
        )

    def test_all_layout_modes_keep_order_and_reflow(self):
        text = "川の近くで、一人「キャー」。山・谷・小さなA12。" * 3
        for direction in ("horizontal", "vertical"):
            for mode in MODES:
                with self.subTest(direction=direction, mode=mode):
                    docs = self.pages(
                        self.doc(
                            text,
                            direction=direction,
                            layout_mode=mode,
                            paper="postcard",
                        )
                    )
                    flat = [g for d in docs for g in d["glyphs"]]
                    self.assertEqual("".join(g["character"] for g in flat), text)
                    self.assertEqual([g["index"] for g in flat], list(range(len(text))))
                    if mode in ("optical", "integrated"):
                        self.assertTrue(
                            all(
                                a["box_mm"][int(direction == "vertical") + 2]
                                <= b["box_mm"][int(direction == "vertical")]
                                for d in docs
                                for a, b in pairwise(d["glyphs"])
                                if a["line"] == b["line"]
                            )
                        )

    def test_placements_roundtrip_and_do_not_edit_shapes(self):
        project = self.doc("三日間、川の近く。", direction="vertical")
        base = self.pages(project)[0]["glyphs"]
        item = deepcopy(project)
        item["placements"] = {"1": {"character": "日", "xy_mm": [1.2, -0.5]}}
        loaded = self.service.load(self.service.stamp(item))["project"]
        self.assertEqual(loaded["placements"], item["placements"])
        shifted = self.pages(loaded)[0]["glyphs"]
        np.testing.assert_allclose(
            np.asarray(shifted[1]["box_mm"]) - base[1]["box_mm"],
            [1.2, -0.5] * 2,
            atol=1e-5,
        )
        self.assertEqual(shifted[1]["local"], base[1]["local"])
        self.assertEqual(shifted[2]["strokes"], base[2]["strokes"])
        item["placements"]["1"]["character"] = "月"
        self.assertEqual(self.pages(item)[0]["glyphs"], base)
        item["placements"]["1"]["xy_mm"] = [100, 5]
        with self.assertRaises(ValueError):
            self.pages(item)

    def test_teacher_fallback_clear_and_source_does_not_change_ink_engine(self):
        known = self.run_job(self.doc("の職", glyph_source="online"), "preview")
        start, missing = known["document"]["glyphs"]
        self.assertIn("observed", start["source_study"]["order"])
        self.assertTrue(start["source_study"]["sample"].startswith("https://"))
        self.assertEqual(
            missing["source_study"]["fallback"], "no-teacher-for-character"
        )
        self.assertEqual(known["track"]["model"], "phase8.1")
        exported, _, _ = self.run_job(self.doc("の職", glyph_source="online"), "film")
        self.assertEqual(json.loads(exported)["variant"], "phase81")
        self.assertTrue(teachers()["roles"])
        meta = learned()["directions"]
        self.assertTrue(
            all(
                set(v["writers"]).isdisjoint({"jawild_8", "jawild_19"})
                for v in meta.values()
            )
        )

    def test_old_project_still_reproduces_and_plotter_remains_locked(self):
        old = self.doc("川の近く。", glyph_engine="phase81")
        for key in ("layout_mode", "glyph_source"):
            old["settings"].pop(key)
        old.pop("placements")
        self.assertEqual(
            self.service.load(old | {"reproduction_sha256": fingerprint(old)})[
                "notice"
            ],
            "",
        )
        item = self.doc(FOCUS, direction="vertical", paper="postcard")
        job = self.run_job(
            {
                "document": item,
                "plotter": {"profile": self.service.plotter_profile.data()},
            },
            "plotter",
        )["jobs"][0]
        self.assertTrue(job["verification"]["simulation_ok"])
        self.assertFalse(job["verification"]["release_allowed"])
        self.assertTrue(
            all(not line or line.startswith(";") for line in job["gcode"].splitlines())
        )

    def test_final_contact_recheck_rejects_known_compound_failures(self):
        text = "挨嗅喉是族伏涙"
        a, b = [
            self.pages(self.doc(text, glyph_engine=engine, shape_mode="fixed"))[0][
                "glyphs"
            ]
            for engine in ("phase81", "phase90")
        ]
        for reference, proposed in zip(a, b, strict=True):
            self.assertEqual(
                proposed["source_study"]["fallback"], "final-contact-recheck"
            )
            self.assertEqual(proposed["local"], reference["local"])

    def test_fullwidth_brackets_and_math_symbols_have_strokes(self):
        text = "（）［］＋－％()[]+-%"
        placed = {}
        for direction in ("horizontal", "vertical"):
            pages = self.pages(self.doc(text, direction=direction))
            glyphs = [g for page in pages for g in page["glyphs"]]
            self.assertEqual("".join(g["character"] for g in glyphs), text)
            for g in glyphs:
                self.assertEqual(g["source"], "authored phase9 symbol")
                self.assertTrue(g["strokes"])
            placed[direction] = np.ptp(
                np.array(glyphs[0]["box_mm"]).reshape(2, 2), axis=0
            )
        self.assertGreater(placed["horizontal"][1], placed["horizontal"][0])
        self.assertGreater(placed["vertical"][0], placed["vertical"][1])
