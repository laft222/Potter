import json
import unittest
from pathlib import Path

from plotter.phase102.profiles import merge_profiles
from plotter.phase103.adaptation import robust_rows
from plotter.studio.layout import paginate
from plotter.studio.service import Service, fingerprint

ROOT = Path(__file__).resolve().parents[1]


def noop(*_):
    pass


def test_rows(high):
    return [{"character": "川", "confidence": 0.7, "global": [n] * 6, "local": [[n] * 12] * 3}
            for n in (0, 1, high)]


class RepeatTests(unittest.TestCase):
    def test_repeated_outlier_weight_is_reduced(self):
        original = test_rows(40)
        result = robust_rows(original)
        self.assertEqual(result[0]["confidence"], original[0]["confidence"])
        self.assertLess(result[2]["confidence"], result[0]["confidence"])
        self.assertEqual(original[2]["confidence"], 0.7)


@unittest.skipUnless((ROOT / "data/kanjivg.zip").is_file(), "run plotter-studio prepare")
class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = Service(ROOT / "phase50.toml")
        cls.engine = cls.service.shapers["phase102"]

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def profile(self, checksum, samples):
        return {
            "schema": "potter-writer-observations/1",
            "source": {
                "name": "Fixture", "labels": "test", "license": "test",
                "image_sha256": checksum * 64,
                "reference_sha256": self.engine.reference.source["archive_sha256"],
            },
            "samples": samples, "gap": 0.5,
        }

    def test_merge_tracks_sources_and_protects_old_project(self):
        one = self.profile("1", test_rows(20))
        two = self.profile("2", test_rows(7))
        profile = merge_profiles([one, two], self.engine)
        self.assertEqual([r["document"] for r in profile["samples"]], [0, 0, 0, 1, 1, 1])
        self.assertEqual(profile["documents"][0]["image_sha256"], "1" * 64)
        self.assertEqual(self.engine.profile(profile), profile)
        self.assertNotIn("documents", self.engine.profile(one))
        with self.assertRaisesRegex(ValueError, "登録済み"):
            merge_profiles([profile, two], self.engine)
        legacy = self.service.stamp(self.service.normalize({"text": "林の川", "writer_profiles": [one]}))
        legacy["settings"].pop("legacy_objective")
        legacy["reproduction_sha256"] = fingerprint({
            k: v for k, v in legacy.items() if k not in ("engine", "sources", "reproduction_sha256")
        })
        self.assertEqual(self.service.load(legacy)["notice"], "")

    def test_distinct_modes_keep_fixed_cells_and_roundtrip(self):
        profile = merge_profiles([self.profile("1", test_rows(20)), self.profile("2", test_rows(4))], self.engine)
        text = "あの川の向こうでぱっと花が咲いた。"
        raw = {"text": text, "writer_profiles": [profile], "settings": {
            "glyph_engine": "phase102", "layout_mode": "fixed", "legacy_objective": "personal",
        }}
        a = self.service.normalize(raw)
        b = self.service.normalize(raw | {"settings": raw["settings"] | {"legacy_objective": "polished"}})
        doc_a = self.service.pages(a, noop)[1][0][0]
        doc_b = self.service.pages(b, noop)[1][0][0]
        self.assertEqual([g["placement"]["origin_mm"] for g in doc_a["glyphs"]],
                         [g["placement"]["origin_mm"] for g in doc_b["glyphs"]])
        self.assertNotEqual(doc_a["glyphs"][2]["local"], doc_b["glyphs"][2]["local"])
        stored, *_ = self.service.run(a, 0, "project", noop, noop)
        restored = self.service.load(json.loads(stored))
        self.assertEqual(restored["notice"], "")
        self.assertEqual(restored["project"]["writer_profiles"], [profile])
        self.assertEqual(restored["project"]["settings"]["legacy_objective"], "personal")

    def test_polished_wrap_avoids_tiny_last_line_without_reordering(self):
        text = "窓辺でぱっと花が咲き、庭が明るくなりました。"
        item = self.service.normalize({"text": text, "settings": {
            "paper": "A5", "layout_mode": "integrated", "size": 7.5, "parser": "off",
            "letter_gap": 0.65, "phrase_gap": 0,
        }})
        engine = self.service.shapers["phase312"]
        old = paginate(engine, item, noop)[0]["glyphs"]
        last_line = old[-1]["line"]
        self.assertLessEqual(sum(g["line"] == last_line for g in old), 2)
        new = paginate(engine, item | {"settings": item["settings"] | {"_balance_short_tail": True}}, noop)[0]["glyphs"]
        self.assertEqual("".join(g["character"] for g in new), text)
        self.assertGreaterEqual(sum(g["line"] == new[-1]["line"] for g in new), 4)
        self.assertEqual(new[-1]["line"], last_line)
