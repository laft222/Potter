import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from plotter.phase40.ink import film
from plotter.phase100.data import example, normalized, partition
from plotter.phase100.engine import vector
from plotter.studio.service import Service

ROOT = Path(__file__).resolve().parents[1]


def noop(*_):
    pass


class DataTests(unittest.TestCase):
    def test_missing_observations_and_uniform_geometry(self):
        paths = [np.array([[5.0, 6.0], [8.0, 9.0], [9.0, 6.0]])]
        row = example("あ", "lod-1", "id", "Stroke LOD", paths)
        self.assertEqual(row["time_mask"], [False] * 3)
        self.assertEqual(row["pressure"], [None] * 3)
        p = normalized(paths)[0]
        curve = vector(p, False)
        np.testing.assert_allclose(curve[:, 0], p[:-1])
        np.testing.assert_allclose(curve[:, -1], p[1:])
        self.assertEqual(
            partition([row, row | {"id": "other"}], "あ", "")["unseen"], [row]
        )


@unittest.skipUnless(
    (ROOT / "data/kanjivg.zip").is_file(), "run plotter-studio prepare"
)
class StudioTests(unittest.TestCase):
    def test_source_provenance_fallback_and_machine_lock(self):
        model = ROOT / "runs/phase10.0/studio.json"
        # Minimal fixture is test data, never published as a measurement.
        with tempfile.TemporaryDirectory() as td:
            config = Path(td) / "studio.toml"
            text = (
                (ROOT / "phase50.toml")
                .read_text()
                .replace("[studio]", '[studio]\nphase100_model = "' + str(model) + '"')
            )
            config.write_text(text)
            service = Service(config, reference=ROOT / "data/kanjivg.zip")
            try:
                if not model.is_file():
                    self.skipTest("run python -m plotter.phase100.train")

                def settings(mode):
                    return {
                        "text": "ここ感",
                        "settings": {
                            "glyph_engine": "phase100",
                            "phase100_method": mode,
                        },
                    }

                for mode in ("direct", "neural"):
                    item = settings(mode)
                    doc = service.run(item, 0, "preview", noop, noop)
                    first, last = doc["document"]["glyphs"][::2]
                    self.assertEqual(
                        first["source_study"]["order"],
                        "observed" if mode == "direct" else "generated",
                    )
                    self.assertEqual(
                        last["source_study"]["fallback"], "coverage-or-style"
                    )
                    self.assertTrue(
                        any(r["code"] == "phase100-fallback" for r in doc["warnings"])
                    )
                    flat = film(doc["track"], "oil", "uniform", width_mm=0.34)
                    self.assertTrue(
                        all(len(set(e["width_mm"])) == 1 for e in flat["events"])
                    )
                    exported, _, _ = service.run(item, 0, "project", noop, noop)
                    self.assertFalse(service.load(json.loads(exported))["notice"])
                job = service.run(
                    {
                        "document": settings("direct"),
                        "plotter": {"profile": service.plotter_profile.data()},
                    },
                    0,
                    "plotter",
                    noop,
                    noop,
                )["jobs"][0]
                self.assertTrue(job["verification"]["simulation_ok"])
                self.assertFalse(job["verification"]["release_allowed"])
                self.assertTrue(
                    all(not l or l.startswith(";") for l in job["gcode"].splitlines())
                )
            finally:
                service.close()
