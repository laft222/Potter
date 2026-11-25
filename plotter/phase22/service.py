"""Web-facing dispatch to the existing generation and motion engines."""

from dataclasses import asdict, fields, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..data import digest, read_json
from ..phase2.data import LETTER, read_pack
from ..phase2.model import component_apply, component_predict, predict
from ..phase2.output import Generator
from ..phase12.curves import warp_glyph
from ..phase14.pipeline import (
    cumulative_metrics,
    pack_phase,
    run_mode,
    scene_from_document,
)
from ..phase21.experiment import load
from ..phase21.model import Controls, VariationEngine

CONTROL_NAMES = {f.name for f in fields(Controls)}
MODELS = {
    "klee": "Klee One · 通常",
    "few": "Klee One · 教師50字",
    "tegomin": "New Tegomin · 教師50字",
    "tekitou": "適当ポエム · 教師50字",
}


class Studio:
    def __init__(self, config, result=None):
        self.config_hash = digest(Path(config).resolve())
        self.plan, self.result, self.seed, self.presets = load(config, result)
        if any(
            x.parent.name == "runs" and x.name == "phase2.1"
            for x in (self.result, *self.result.parents)
        ):
            raise ValueError("Phase 2.2 needs a separate output folder")
        self.previous = Path(config).resolve().parent / "runs" / "phase2.1"

    @lru_cache(maxsize=16)
    def generator(self, model, method=None):
        if model not in MODELS:
            raise ValueError("未知の学習元です")
        model_root = self.plan.output / "models"
        profile = None
        if model in {"tegomin", "tekitou"}:
            source = "tekitou" if model == "tegomin" else "tegomin"
            model_root = self.previous / "writers"
            file = f"{source}-base.json.gz"
            profile = model_root / f"{model}-50.json"
        else:
            file = f"{self.plan.primary}{'-50' if model == 'few' else ''}.json.gz"
        return Generator(self.plan, model_root / file, method, profile=profile)

    def manifest(self):
        return {
            "models": MODELS,
            "defaultSeed": self.seed,
            "presets": {k: asdict(v) for k, v in self.presets.items()},
            "letter": LETTER,
            "controls": {
                name: (
                    0.95 if name == "correlation" else 1 if name == "neatness" else 3
                )
                for name in sorted(CONTROL_NAMES)
            },
            "methods": [
                "glyph",
                "stroke_stats",
                "stroke_rbf",
                "component",
                "hierarchical",
                "mlp",
                "gnn",
            ],
            "transferMethods": ["hierarchical"],
        }

    def request(self, payload):
        model = payload.get("model", "klee")
        method = payload.get("method") or None
        if method is not None and not isinstance(method, str):
            raise ValueError("方式を指定してください")
        gen = self.generator(model, method)
        text = payload.get("text", "")
        if not isinstance(text, str) or len(text) > 220:
            raise ValueError("文章は220文字まで入力できます")
        seed = payload.get("seed", self.seed)
        variant = payload.get("variant", 1)
        columns = payload.get("columns", 24)
        if (
            type(seed) is not int
            or not 0 <= seed < 2**32
            or type(variant) is not int
            or not 0 <= variant <= 1000
            or type(columns) is not int
            or not 1 <= columns <= 40
        ):
            raise ValueError("シード、変種番号、行の字数を確認してください")
        name = payload.get("preset", "natural")
        if name not in self.presets:
            raise ValueError("プリセットを指定してください")
        overrides = payload.get("controls", {})
        if not isinstance(overrides, dict) or set(overrides) - CONTROL_NAMES:
            raise ValueError("制御項目が不正です")
        if any(type(v) not in (float, int) for v in overrides.values()):
            raise ValueError("制御値には数値を入力してください")
        if name == "legacy" and set(overrides) - {"variation"}:
            raise ValueError("従来方式では全体強度のみ指定できます")
        controls = replace(self.presets[name], **overrides)
        return gen, text, seed, variant, columns, name, controls

    def generate(self, payload, motion=()):
        gen, text, seed, variant, columns, name, controls = self.request(payload)
        engine = VariationEngine(gen, controls, name == "legacy")
        doc, _ = engine.document(text, seed, variant, columns)
        doc["phase22"] = {
            "request": {
                **payload,
                "text": text,
                "seed": seed,
                "variant": variant,
                "model": payload.get("model", "klee"),
                "method": gen.method,
                "preset": name,
                "columns": columns,
                "controls": asdict(controls),
            },
            "settings_sha256": self.config_hash,
            "renderer": "phase22_svg_v1",
            "profile_sha256": gen.adapter
            and self.profile_hash(payload.get("model", "klee")),
        }
        doc["component_groups"] = {
            c: [
                {"element": el, "position": pos, "stroke_indexes": list(ids)}
                for el, pos, ids in gen.features(c)["parts"]
            ]
            for c in {r["character"] for r in doc["glyphs"]}
        }
        result = {"document": doc}
        if motion:
            if len(doc["glyphs"]) > 75:
                raise ValueError("運筆シミュレーションは75字までです")
            result["motion"] = self.motion(doc, gen, motion)
        return result

    def profile_hash(self, model):
        return (
            digest(self.previous / "writers" / f"{model}-50.json")
            if model in {"tegomin", "tekitou"}
            else None
        )

    def motion(self, doc, gen, modes):
        settings = gen.plan.phase14
        scene = scene_from_document(doc, 8.0, gen.kana_hash)
        profiles = {r["glyph_index"]: r.get("motion_profile") for r in doc["glyphs"]}
        for group in ("base", "corrected"):
            for r in scene[group]:
                if profiles[r["glyph_index"]]:
                    r["motion_profile"] = profiles[r["glyph_index"]]
        output = {}
        for mode in modes:
            records, phases = run_mode(scene, settings, mode)
            machine = settings.machine if mode == "a1" else None
            output[mode] = {
                "em_mm": 8.0,
                "stats": cumulative_metrics(phases, records, machine, settings.pen),
                "settings": {
                    "human": asdict(settings.human),
                    "pen": asdict(settings.pen),
                    "machine": asdict(machine) if machine else None,
                },
                "strokes": [
                    {
                        "segments": r["curve"].tolist(),
                        "glyph_index": r["glyph_index"],
                        "stroke_id": r["stroke_id"],
                        "stroke_order": r["stroke_order"],
                    }
                    for r in records
                ],
                "timeline": [pack_phase(p, settings.pen, machine) for p in phases],
            }
        return output

    def single_document(self, gen, char, curves, label):
        glyph = gen.glyphs[char]
        records = [
            {
                "stroke_id": s.id,
                "stroke_order": i,
                "component_path": list(s.component_path),
                "curve_parameters": {"segments": np.asarray(c).tolist()},
            }
            for i, (s, c) in enumerate(zip(glyph.strokes, curves, strict=True), 1)
        ]
        return {
            "glyphs": [
                {
                    "glyph_index": 0,
                    "character": char,
                    "origin": [0, 0],
                    "strokes": records,
                    "training_status": label,
                }
            ],
            "coordinate_system": {"size": [109, 109]},
            "source": gen.model["source"],
            "component_groups": {
                char: [
                    {"element": el, "position": pos, "stroke_indexes": list(ids)}
                    for el, pos, ids in gen.features(char)["parts"]
                ]
            },
        }

    def few_information(self):
        gen = self.generator("few")
        test = read_json(self.plan.output / "split.json")["test"]
        return {
            "training": gen.model["train_characters"],
            "heldout": test,
            "default": "感",
            "model_sha256": gen.model_hash,
        }

    def evaluation_reference(self, char):
        # This endpoint is deliberately separate. Generation never opens this file.
        info = self.few_information()
        if char not in info["heldout"] or char in info["training"]:
            raise ValueError("評価用の取り置き文字を指定してください")
        gen = self.generator("few")
        data = read_pack(
            self.plan.output / "teachers" / self.plan.primary / "test.json.gz"
        )
        teacher = data["rows"].get(char)
        if teacher is None:
            raise ValueError("この文字の評価参考軌跡はありません")
        glyph = gen.glyphs[char]
        expected = warp_glyph(
            glyph, np.asarray(teacher["global"]), np.asarray(teacher["local"])
        )
        return {
            "reference": self.single_document(
                gen, char, [s.cubics for s in glyph.strokes], "KanjiVG"
            ),
            "evaluation": self.single_document(
                gen, char, expected, "評価専用のフォント推定"
            ),
            "confidence": teacher["confidence"],
            "teacher_source": data["source"],
        }

    def hierarchy(self, payload):
        gen = self.generator("klee", payload.get("method") or "gnn")
        char = payload.get("text")
        if (
            not isinstance(char, str)
            or len(char) != 1
            or char not in self.plan.repertoire
        ):
            raise ValueError("常用漢字1字を指定してください")
        if "component" not in gen.model:
            raise ValueError("階層表示には構成要素モデルが必要です")
        glyph, desc = gen.glyphs[char], gen.features(char)
        globe, local = predict(gen.model, desc, gen.method)
        part = component_apply(desc, component_predict(gen.model["component"], desc))
        residual = (local - part).reshape(len(local), 6, 2)
        t = np.linspace(0, 1, 6)[None, :, None]
        linear = (residual[:, :1] * (1 - t) + residual[:, -1:] * t).reshape(
            len(local), 12
        )
        stages = [("KanjiVG", [s.cubics for s in glyph.strokes])]
        for name, delta in (
            ("文字全体", np.zeros_like(local)),
            ("構成要素", part),
            ("筆画の始終点", part + linear),
            ("局所曲線", local),
        ):
            stages.append((name, warp_glyph(glyph, globe, delta)))
        return {
            "stages": [
                {
                    "label": name,
                    "document": self.single_document(gen, char, c, gen.status(char)),
                }
                for name, c in stages
            ],
            "method": gen.method,
            "model_sha256": gen.model_hash,
        }
