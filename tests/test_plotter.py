"""Offline unit and integration tests; the fixture glyphs are synthetic."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
from xml.etree import ElementTree as ET

import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from PIL import Image

from plotter.cli import main
from plotter.data import (
    Reference,
    WriterFont,
    config_from,
    parse_glyph,
    read_json,
    split_characters,
)
from plotter.export import trajectory
from plotter.geometry import deform, evaluate, global_design, stroke_design
from plotter.model import reference_prediction
from plotter.stroke_data import estimate_centerline, train_strokes
from plotter.stroke_metrics import compare_curves
from plotter.stroke_synthetic import PENS, render_ink

CHARS = "あいうえおか"
SHAPES = (
    "M 20,84 C 45,64 60,40 87,18",
    "M 22,18 C 42,36 65,65 84,87",
    "M 19,84 Q 67,-2 84,84",
    "M 20,20 Q 54,102 88,20",
    "M 21,51 L 87,51",
    "M 55,21 L 55,86",
)


def svg(path, extra=""):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:kvg="https://kanjivg.tagaini.net/"
        viewBox="0 0 109 109">
        <g id="kvg:StrokePaths_fixture">
          <g id="outer" kvg:element="字"><g id="part" kvg:radical="general">
            <path id="fixture-s1" kvg:type="㇒" d="{path}"/>
            {extra}
          </g></g>
        </g>
    </svg>'''


def build_font(path, is_ttf):
    order = [".notdef", *[f"glyph{i}" for i in range(len(CHARS))], "blank"]
    builder = FontBuilder(1000, isTTF=is_ttf)
    builder.setupGlyphOrder(order)
    builder.setupCharacterMap({**dict(zip(map(ord, CHARS), order[1:])), ord("ヷ"): "blank"})
    shapes = {}
    for i, name in enumerate(order):
        pen = TTGlyphPen(None) if is_ttf else T2CharStringPen(1000, None)
        if name not in {".notdef", "blank"}:
            pen.moveTo((220 + i*10, 140))
            pen.lineTo((315 + i*10, 140))
            pen.lineTo((730 - i*15, 680))
            pen.lineTo((640 - i*15, 700))
            pen.closePath()
        shapes[name] = pen.glyph() if is_ttf else pen.getCharString()
    if is_ttf:
        builder.setupGlyf(shapes)
    else:
        builder.setupCFF("FixtureRegular", {"FullName": "Fixture Regular"}, shapes, {})
    builder.setupHorizontalMetrics({n: (1000, 0) for n in order})
    builder.setupHorizontalHeader(ascent=900, descent=-100)
    builder.setupNameTable({"familyName": "Fixture", "styleName": "Regular",
                            "uniqueFontIdentifier": "Fixture", "fullName": "Fixture Regular",
                            "psName": "FixtureRegular"})
    builder.setupOS2(sTypoAscender=900, sTypoDescender=-100, usWinAscent=900, usWinDescent=100)
    builder.setupPost()
    builder.save(path)


class GeometryTests(TestCase):
    def test_svg_hierarchy_order_and_exact_deformation(self):
        path = "M 16,45 Q 50,10 60,45 L 89,48"
        second = '<path id="fixture-s2" d="M 43,10 L 49,90"/>'
        glyph = parse_glyph(svg(path, second).encode(), "あ", {})
        stroke = glyph.strokes[0]
        self.assertEqual(stroke.component_path, ("outer", "part"))
        self.assertEqual(glyph.components[1]["radical"], "general")
        self.assertEqual(stroke.kind, "㇒")
        self.assertEqual(len(stroke.cubics), 2)
        self.assertIn("crossing", [r.kind for r in glyph.relationships])
        global_p = np.array([5., 3., 12., -4., 6., -7.])
        local_p = np.array([2., 4., 8., -4., 11., 8., -9., -13.])
        t = np.linspace(0, 1, 83)
        base = evaluate(stroke.cubics, t)
        expected = base + global_design(base) @ global_p + stroke_design(stroke, base, t) @ local_p
        out = deform(stroke, global_p, local_p)
        np.testing.assert_allclose(evaluate(out, t), expected, atol=1e-10)
        np.testing.assert_allclose(out[:-1, 3], out[1:, 0])

    def test_pen_events_and_reference_provenance(self):
        glyph = parse_glyph(svg(SHAPES[0]).encode(), "あ", {"license": "CC-BY-SA-3.0"})
        result = trajectory(glyph, reference_prediction(glyph), "reference", {})
        stroke, = result["strokes"]
        self.assertEqual(result["unicode"], "U+3042")
        self.assertEqual([e["pen_state"] for e in result["pen_events"]], ["up", "down", "down", "up"])
        self.assertEqual(result["pen_events"][0]["position"], stroke["start"])
        self.assertEqual(result["pen_events"][-1]["position"], stroke["end"])
        self.assertIsNone(stroke["pressure"])
        self.assertIsNone(stroke["timestamp"])
        self.assertEqual(result["metadata"]["reference"]["license"], "CC-BY-SA-3.0")

    def test_split_groups_voicing_small_kana_and_cmap_aliases(self):
        glyphs = tuple("あぁいえうかがカさな")
        cmap = {ord(c): c for c in glyphs}
        cmap[ord("カ")] = "か"
        train, heldout = split_characters(glyphs, ("ぁ", "が"), .2, 8, cmap)
        self.assertEqual(set(heldout), set("あぁかがカ"))
        self.assertEqual(set(train), set("いえうさな"))

    def test_centerline_metrics_distinguish_translation_direction_and_crossings(self):
        glyph = parse_glyph(svg("M 20,50 L 80,50", '<path id="fixture-s2" d="M 47,20 L 47,82"/>').encode(), "あ", {})
        first, second = [stroke.cubics for stroke in glyph.strokes]
        score, strokes, _ = compare_curves([first + [0, 5]], [first])
        self.assertAlmostEqual(score["arc_mean_distance"], 5)
        self.assertAlmostEqual(score["stroke_chamfer"], 5)
        self.assertAlmostEqual(score["normalized_shape_distance"], 0)
        self.assertAlmostEqual(strokes[0]["end_error"], 5)
        reversed_score, _, _ = compare_curves([first[::-1, ::-1]], [first])
        self.assertAlmostEqual(reversed_score["stroke_chamfer"], 0)
        self.assertAlmostEqual(reversed_score["heading_error_deg"], 180)
        self.assertAlmostEqual(reversed_score["frechet"], 60)
        score, _, pairs = compare_curves([first, second+[40, 0]], [first, second])
        self.assertEqual(score["missing_crossings"], 1)
        self.assertEqual(pairs[0]["missing_crossings"], 1)

    def test_synthetic_recovery_and_width_invariance(self):
        glyph = parse_glyph(svg("M 20,50 L 80,50").encode(), "あ", {})
        base = [glyph.strokes[0].cubics]
        ground_truth = [base[0] + [3, 6]]
        thin = render_ink(ground_truth, PENS["thin_round"], 144)
        wide = render_ink(ground_truth, PENS["wide_round"], 144)
        self.assertTrue(np.any(wide != thin))
        self.assertAlmostEqual(compare_curves(ground_truth, ground_truth)[0]["stroke_chamfer"], 0)
        base_error = compare_curves(base, ground_truth)[0]["stroke_chamfer"]
        for mask in (thin, wide):
            _, centerlines, _, _ = estimate_centerline(glyph, mask, 12)
            self.assertLess(compare_curves(centerlines, ground_truth)[0]["stroke_chamfer"], base_error / 2)


class PipelineTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.font = self.root / "fixture.ttf"
        build_font(self.font, True)
        self.config = self.root / "experiment.toml"
        self.config.write_text('''
[reference]
path = "reference"
[writer]
preset = "local"
path = "fixture.ttf"
id = "fixture"
[training]
characters = "あいうえおかヷ"
holdout = "おか"
resolution = 96
fit_iterations = 5
min_confidence = 0
[generation]
variants = 3
[output]
path = "run"
''', encoding="utf-8")
        directory = self.root / "reference"
        directory.mkdir()
        for character, path in zip(CHARS, SHAPES):
            (directory / f"{ord(character):05x}.svg").write_text(svg(path), encoding="utf-8")

    def call(self, *args):
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["--config", str(self.config), *map(str, args)]), 0, output.getvalue())

    def test_heldout_is_unread_by_alignment_and_can_be_generated_without_font(self):
        self.call("prepare")
        run = self.root / "run"
        manifest = read_json(run / "split.json")
        self.assertEqual(manifest["heldout"], ["お", "か"])
        self.assertEqual(manifest["skipped"]["ヷ"], "writer_empty_outline")
        calls = []
        real = WriterFont.mask

        def track(instance, character, resolution):
            calls.append(character)
            return real(instance, character, resolution)

        with mock.patch.object(WriterFont, "mask", track):
            self.call("fit")
        self.assertEqual(calls, manifest["train"])
        aligned = read_json(run / "alignments.json")
        self.assertFalse(set(aligned["records"]) & set(manifest["heldout"]))
        self.call("train")
        self.call("evaluate")
        report = read_json(run / "evaluation" / "report.json")
        self.assertEqual(report["summary"]["heldout"]["count"], 2)
        self.assertIn("hybrid", report["available_methods"])
        self.assertTrue((run / "evaluation" / "comparison-01.png").exists())
        self.font.unlink()
        first, second = self.root / "first", self.root / "second"
        self.call("generate", "お", "--out", first, "--seed", 7)
        self.call("generate", "お", "--out", second, "--seed", 7)
        names = read_json(first / "index.json")["glyphs"]
        for record in names:
            files = record["files"]
            self.assertEqual((first / files["json"]).read_bytes(), (second / files["json"]).read_bytes())
            self.assertTrue(ET.parse(first / files["svg"]).getroot().tag.endswith("svg"))
            with Image.open(first / files["png"]) as image:
                self.assertEqual(image.size, (144, 144))
        variants = [read_json(first / row["files"]["json"]) for row in names]
        self.assertFalse(variants[0]["metadata"]["used_to_train"])
        self.assertNotEqual(variants[0]["strokes"][0]["curve_parameters"], variants[1]["strokes"][0]["curve_parameters"])

    def test_open_type_cff_and_reference_store(self):
        font_path = self.root / "fixture.otf"
        build_font(font_path, False)
        content = self.config.read_text(encoding="utf-8").replace("fixture.ttf", "fixture.otf")
        self.config.write_text(content, encoding="utf-8")
        config = config_from(self.config)
        font = WriterFont(config)
        mask, clipped = font.mask("あ", 96)
        self.assertFalse(clipped)
        self.assertGreater(mask.sum(), 50)
        with Reference(config.reference) as reference:
            self.assertFalse(reference.has("A"))
            self.assertEqual(reference.read("あ").source["file"], "03042.svg")

    def test_phase11_saved_targets_separate_training_and_evaluation(self):
        self.call("prepare")
        splitfile = self.root / "run/split.json"
        original_manifest = splitfile.read_bytes()
        manifest = read_json(splitfile)
        targets = self.root / "phase11/targets"
        results = self.root / "phase11/geometry"
        self.call("estimate-strokes", "--out", targets, "--min-confidence", "0")
        heldout = targets / "heldout.json"
        with self.assertRaisesRegex(ValueError, "does not match"):
            train_strokes(config_from(self.config), manifest, heldout)
        hidden = targets / "heldout.hidden"
        heldout.rename(hidden)
        self.font.unlink()
        self.call("train-strokes", "--targets", targets, "--out", results)
        hidden.rename(heldout)
        model_path = results / "model.json"
        model = read_json(model_path)
        self.assertTrue(model["geometry_only"])
        self.assertNotIn("width", model)
        self.assertTrue(set(model["used_training_characters"]).isdisjoint(manifest["heldout"]))
        self.call("evaluate-strokes", "--targets", targets, "--model", model_path, "--out", results, "--samples", 16)
        report = read_json(results / "report.json")
        self.assertEqual(report["summary"]["groups"]["heldout_all"]["count"], 2)
        self.assertTrue(report["summary"]["variation"]["same_seed_exact"])
        self.assertTrue((results / "strokes-01.png").is_file())
        self.assertTrue((results / "strokes.csv").is_file())
        exported = read_json(results / "trajectories.json")["お"]
        self.assertIsNone(exported["strokes"][0]["ink_radius_profile"])
        self.assertEqual(original_manifest, splitfile.read_bytes())
