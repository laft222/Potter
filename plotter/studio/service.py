"""A page pipeline shared by the Studio web server and scripted callers."""

import base64
import json
import tomllib
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import ClassVar

import numpy as np

from ..data import Reference
from ..phase102 import DEFAULTS as LEGACY_DEFAULTS, KNOBS, SELECTORS, normalize_rules
from ..phase103 import OBJECTIVES
from ..phase104 import jobs as training_sheets
from ..phase40.ink import film
from ..phase40.motion import Settings, motion
from ..phase60.backend import A1Simulation
from . import export, ocr
from .layout import FLOW_KEYS, Phase70, Phase80, Phase81, Phase90, Phase312, paginate, translated
from .parts import plan_transfer
from .plotter_jobs import MachineSimulation, simulate
from .project import GLYPH_ENGINES, IMPORT_SOURCE_KEYS, PAPERS, SCHEMA, STYLES, TEMPLATES, project
from .quality import motion_quality, quality

TIME_KEYS = ("pressure", "draw_speed", "air_speed", "sweep", "stop", "hook")
INK_KEYS = ("pen", "color", "width_mm")
PAPER_KEYS = ("ruling",)
PRESET_PAGE_KEYS = {"paper", "width", "height", "direction", "top", "right", "bottom", "left", "size", "ruling", "template"}


def json_bytes(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def fingerprint(data):
    return sha256(json_bytes(data)).hexdigest()


def subset(settings, keys):
    return {k: settings[k] for k in keys}


class Cache:
    def __init__(self, limit):
        self.limit = limit
        self.data = OrderedDict()
        self.lock = Lock()

    def get(self, key, create):
        with self.lock:
            if key in self.data:
                self.data.move_to_end(key)
                return self.data[key], True
        value = create()
        with self.lock:
            self.data[key] = value
            self.data.move_to_end(key)
            while len(self.data) > self.limit:
                self.data.popitem(last=False)
        return value, False


def track_stats(track):
    events = track["events"]
    length = {"contact": 0.0, "pen_up": 0.0}
    for row in events:
        length[row["state"]] += float(
            np.linalg.norm(np.diff(row["samples"]["xy_mm"], axis=0), axis=1).sum()
        )
    return {
        "seconds": events[-1]["samples"]["t_s"][-1] if events else 0,
        "draw_mm": round(length["contact"], 2),
        "air_mm": round(length["pen_up"], 2),
        "contacts": sum(row["state"] == "contact" for row in events),
    }


def blank_track(document):
    track = {
        "schema": "potter-writing-motion/1",
        "text": document["text"],
        "direction": document["direction"],
        "style": document["style"],
        "centerline_sha256": fingerprint([]),
        "page_mm_per_unit": 0.1,
        "frame_units": document["frame_units"],
        "origin": "top-left; x right, y down",
        "provenance": {"time_and_kinematics": "empty page"},
        "events": [],
    }
    return {**track, "motion_sha256": fingerprint(track)}


class Service:
    engines: ClassVar = {
        "document": "studio-layout/1",
        "motion": "phase4.0",
        "film": "phase4.0-E",
    }

    def __init__(self, config, *, engine=None, reference=None, machine: MachineSimulation | None = None, hardware=None):
        self.hardware = hardware
        self.machine = machine if machine is not None else A1Simulation()
        path = Path(config).resolve()
        with path.open("rb") as f:
            cfg = tomllib.load(f)
        self.config = cfg["studio"]
        self.defaults = cfg["document"]
        self.ocr_models = path.parent / self.config["ocr_models"]
        machine_config = self.config.get("plotter_profile")
        self.plotter_profile = self.machine.initial(path.parent / machine_config if machine_config else None)
        if engine is None:
            self.reference = Reference(
                reference or path.parent / self.config["reference"]
            )
            engine = Phase312(self.reference)
        else:
            self.reference = None
        self.engine = engine
        self.shapers = {"phase312": engine}
        if self.reference is not None:
            self.shapers["phase70"] = Phase70(self.reference)
            self.shapers["phase80"] = Phase80(self.reference)
            self.shapers["phase81"] = Phase81(self.reference)
            self.shapers["phase90"] = Phase90(self.reference)
            measured = path.parent / self.config.get("phase100_model", "runs/phase10.0/studio.json")
            if measured.is_file():
                from ..phase100.engine import Phase100

                self.shapers["phase100"] = Phase100(self.reference, measured)
            legacy = path.parent / "phase102.toml"
            if legacy.is_file():
                from ..phase102.engine import Phase102

                with legacy.open("rb") as f:
                    spec = tomllib.load(f)["legacy"]
                self.shapers["phase102"] = Phase102(self.reference, legacy.parent, spec)
        self.writer_cache = Cache(6)
        self.layout_cache = Cache(4)
        self.quality_cache = Cache(14)
        self.motion_cache = Cache(9)
        self.film_cache = Cache(12)
        self.image_cache = Cache(10)

    def close(self):
        if self.hardware is not None:
            self.hardware.close()
        if self.reference is not None:
            self.reference.close()

    def normalize(self, raw):
        item = project(raw, self.defaults, self.config["max_text"])
        if item["settings"]["glyph_engine"] not in self.shapers:
            raise ValueError("この環境では指定された字形エンジンを利用できません。")
        profiles = raw.get("writer_profiles", [])
        if not isinstance(profiles, list) or len(profiles) > 2:
            raise ValueError("筆跡プロフィールは2人分まで保存できます。")
        if profiles:
            if "phase102" not in self.shapers:
                raise ValueError("この環境では筆跡プロフィールを利用できません。")
            item["writer_profiles"] = [self.shapers["phase102"].profile(value) for value in profiles]
        rules = raw.get("writer_rules", {})
        if rules:
            item["writer_rules"] = normalize_rules(rules)
        return item

    def stamp(self, item):
        cfg = item["settings"]
        engine = self.shapers[cfg["glyph_engine"]]
        engines = {**self.engines, "shaping": engine.version}
        if cfg["glyph_engine"] == "phase80":
            engines.update(motion="phase8.0", film="phase8.0-contact")
        if cfg["glyph_engine"] in {"phase81", "phase90", "phase100"}:
            engines.update(motion="phase8.1", film="phase8.1-rolling")
        sources = [engine.provenance]
        if cfg["glyph_engine"] == "phase102":
            engines["legacy_assets"] = engine.asset_ids
            if cfg["legacy_objective"] != "legacy":
                engines["writer_objective"] = "phase10.3/1"
            sources = list(engine.sources)
            for profile in item.get("writer_profiles", []):
                sources.append(profile["source"])
                sources.extend(profile.get("documents", []))
            if "parts" in engine.asset_ids:
                sources.append({"name": "Phase 2.9", "usage": "noncommercial research where IngCrowd is involved",
                                "source": "https://github.com/laft222/Potter/blob/codex/handwriting-teacher-retraining/docs/phase2.9.md"})
        if "imported_glyphs" in item:
            sources.append(item["imported_glyphs"])
        explicit_layout = cfg["layout_mode"]
        polished_auto = cfg["glyph_engine"] == "phase102" and cfg["legacy_objective"] == "polished" and explicit_layout == "auto"
        if cfg["glyph_engine"] in {"phase90", "phase100"} or explicit_layout not in {"auto", "bounds"} or polished_auto:
            from ..phase90.spacing import learned

            engines["space"] = "phase9.0/1"
            if (
                cfg["glyph_engine"] in {"phase90", "phase100"} and explicit_layout == "auto"
                or explicit_layout in {"learned", "integrated"} or polished_auto
            ):
                engines["layout_model_sha256"] = fingerprint(learned())
        if cfg["glyph_engine"] == "phase90":
            from ..phase90.glyphs import teachers

            model = teachers()
            engines["glyph_model_sha256"] = fingerprint(model)
            sources.extend(value[1] for key, value in model["licenses"].items() if key != "reference")
        if cfg["glyph_engine"] == "phase100":
            from ..phase100.data import ATTRIBUTION

            sources.extend(ATTRIBUTION.values())
            if cfg["phase100_ink"] == "uniform":
                engines["film"] = "phase10.0-uniform"
        return {
            **item,
            "engine": engines,
            "sources": sources,
            "reproduction_sha256": fingerprint(item),
        }

    def metadata(self):
        from ..phase90.glyphs import SOURCES
        from ..phase90.spacing import MODES

        chosen = TEMPLATES[self.defaults["template"]]
        default = self.stamp(self.normalize({"text": chosen["text"]}))
        return {
            "project": default,
            "papers": PAPERS,
            "templates": TEMPLATES,
            "styles": STYLES,
            "glyph_engines": {key: GLYPH_ENGINES[key] for key in self.shapers},
            "glyph_sources": SOURCES,
            "legacy": self.shapers["phase102"].capabilities() if "phase102" in self.shapers else None,
            "layout_modes": {"auto": "エンジンの推奨", **MODES},
            "max_text": self.config["max_text"],
            "ocr": ocr.available(self.ocr_models),
            "plotter": self.machine.options(self.plotter_profile),
            "hardware": {"live": bool(self.hardware.allowed_ip)} if self.hardware is not None else None,
            "style_examples": {
                style: [
                    s["cubics"]
                    for s in next(
                        self.engine.shape_line(
                            "こ",
                            self.defaults | {"style": style},
                            lambda *_: {},
                            0,
                            lambda: None,
                        )
                    )["strokes"]
                ]
                for style in STYLES
            },
        }

    def load(self, raw):
        if not isinstance(raw, dict):
            raise TypeError("JSONファイルにプロジェクトがありません。")
        if raw.get("schema") == SCHEMA:
            result = self.stamp(self.normalize(raw))
            prior = raw.get("reproduction_sha256")
            notice = (
                "エンジン・参照データのバージョンが異なります。"
                if raw.get("engine")
                and (
                    raw["engine"] != result["engine"]
                    or raw.get("sources") != result["sources"]
                )
                else ""
            )
            current = result["reproduction_sha256"]
            if prior and prior != current:
                old_item = self.normalize(raw)
                for key in {"glyph_engine", "lift", "shape_mode", "layout_mode", "glyph_source", "phase100_method", "phase100_writer", "phase100_variant", "phase100_ink", *LEGACY_DEFAULTS} - raw.get("settings", {}).keys():
                    old_item["settings"].pop(key, None)
                if "placements" not in raw:
                    old_item.pop("placements", None)
                current = fingerprint(old_item)
            if prior and prior != current:
                notice += " 保存時の設定ハッシュと異なるため再計算します。"
            return {"project": result, "notice": notice}
        # Research Lab and earlier centerline documents can be wrapped by a CLI.
        old = raw.get("document", raw)
        if (
            not isinstance(old, dict)
            or not isinstance(old.get("glyphs"), list)
            or not isinstance(old.get("text"), str)
        ):
            raise TypeError(
                "Studioプロジェクトか、本文付きの旧字形JSONを選択してください。"
            )
        text = translated(old["text"])
        positions = [(i, c) for i, c in enumerate(text) if not c.isspace()]
        if len(positions) != len(old["glyphs"]) or len(positions) > 512:
            raise ValueError(
                "旧字形JSONの本文と筆画の文字数が一致しないか、512字を超えています。"
            )
        coord = old.get("coordinate_system")
        research = old.get("kind") == "mixed-script-stroke-document"
        cell = coord.get("cell", 109) if research and isinstance(coord, dict) else 109
        if research and (type(cell) not in (int, float) or not 1 <= cell <= 10_000):
            raise ValueError("研究用字形JSONの文字枠寸法が不正です。")
        edits = {}
        for (index, char), glyph in zip(positions, old["glyphs"], strict=True):
            if (
                not isinstance(glyph, dict)
                or not isinstance(glyph.get("character"), str)
                or translated(glyph["character"]) != char
                or not isinstance(glyph.get("strokes"), list)
            ):
                raise ValueError("旧字形JSONの文字順を確認してください。")
            originals = glyph["strokes"]
            if research and originals:
                if not all(isinstance(s, dict) and type(s.get("stroke_order")) is int for s in originals):
                    raise ValueError("研究用字形JSONの筆順が不正です。")
                originals = sorted(originals, key=lambda stroke: stroke["stroke_order"])
                if [s["stroke_order"] for s in originals] != list(range(1, len(originals) + 1)):
                    raise ValueError("研究用字形JSONの筆順が不正です。")
            raw_curves = []
            for stroke in originals:
                parameters = stroke.get("curve_parameters") if research else None
                raw_curves.append(
                    parameters.get("segments") if isinstance(parameters, dict)
                    else stroke.get("cubics") if isinstance(stroke, dict) else None
                )
            if not raw_curves:
                continue
            paths = [np.asarray(c, dtype=float) for c in raw_curves]
            if any(
                p.ndim != 3
                or p.shape[1:] != (4, 2)
                or not p.size
                or not np.isfinite(p).all()
                for p in paths
            ):
                raise ValueError("旧字形JSONの曲線形式が不正です。")
            cloud = np.concatenate(paths).reshape(-1, 2)
            center = (cloud.min(0) + cloud.max(0)) * 0.5
            scale = 100 / cell if research else 1
            parts = {}
            group_map = old.get("component_groups")
            groups = group_map.get(glyph["character"]) if isinstance(group_map, dict) else None
            if research and isinstance(groups, list):
                for part, group in enumerate(groups):
                    if not isinstance(group, dict) or not isinstance(group.get("stroke_indexes"), list):
                        continue
                    name = group.get("element")
                    if isinstance(name, str) and len(name) <= 24 and part <= 64:
                        for index_in_glyph in group["stroke_indexes"]:
                            if type(index_in_glyph) is int:
                                parts[index_in_glyph] = (name, part)
            strokes = []
            for j, (path, original) in enumerate(zip(paths, originals, strict=True)):
                name, part = parts.get(j, (original.get("component") or "", j))
                strokes.append({
                    "cubics": ((path - center) * scale + 50.0).round(5).tolist(),
                    "component": name,
                    "part": part,
                })
            edits[str(index)] = {"character": char, "strokes": strokes}
        direction = coord.get("writing_direction") if research and isinstance(coord, dict) else None
        cfg = {
            "direction": old.get("direction", direction or self.defaults["direction"]),
            "template": "blank",
            "ruling": "none",
        }
        if old.get("style") in STYLES:
            cfg["style"] = old["style"]
        data = {"text": text, "settings": cfg, "occurrences": edits}
        if research:
            source = old.get("source")
            provenance = dict(source) if isinstance(source, dict) else {}
            writer = old.get("writer_provenance")
            if isinstance(writer, dict):
                provenance.update(trajectory_origin=writer.get("kind"), usage=writer.get("usage"))
            provenance["model_sha256"] = old.get("model_sha256")
            data["imported_glyphs"] = {
                "format": old["kind"],
                "document_sha256": fingerprint(old),
                **{key: provenance[key] for key in IMPORT_SOURCE_KEYS if isinstance(provenance.get(key), str)},
            }
        item = self.normalize(data)
        return {
            "project": self.stamp(item),
            "notice": "旧JSONから文字内の曲線と筆順を取り込みました。用紙座標と筆画間・文字間の接触はStudioで再構成します。",
        }

    def pages(self, item, check):
        engine = self.shapers[item["settings"]["glyph_engine"]]
        cfg = item["settings"]
        modern = cfg["glyph_engine"] in {"phase80", "phase81", "phase90", "phase100"}
        keys = FLOW_KEYS + ("layout_mode",) + (("sweep", "hook", "stop") if modern else ())
        if cfg["glyph_engine"] in {"phase81", "phase90", "phase100"}:
            keys += ("shape_mode",)
            if cfg["shape_mode"] == "dynamic":
                keys += ("draw_speed",)
        if cfg["glyph_engine"] == "phase90":
            keys += ("glyph_source",)
        if cfg["glyph_engine"] == "phase100":
            keys += ("phase100_method", "phase100_writer", "phase100_variant", "glyph_source")
        settings = subset(cfg, keys)
        data = {key: item[key] for key in ("text", "library", "occurrences", "placements")}
        if cfg["glyph_engine"] == "phase102":
            settings.update(subset(cfg, (*KNOBS, *SELECTORS)))
            data.update(writer_profiles=item.get("writer_profiles", []), writer_rules=item.get("writer_rules", {}))
        key = fingerprint([engine.version, settings, data])

        def place():
            if cfg["glyph_engine"] != "phase102":
                return paginate(engine, item, check)
            objective = cfg["legacy_objective"]
            robust = objective != "legacy"
            profiles = [
                self.writer_cache.get(
                    (engine.model_hash, fingerprint(profile), robust),
                    lambda: engine.fit_profile(profile, robust=robust),
                )[0] for profile in data["writer_profiles"]
            ]
            updated = cfg | {"_writer_models": profiles, "_writer_rules": data["writer_rules"]}
            if objective == "polished" and cfg["layout_mode"] == "auto":
                updated["layout_mode"] = "integrated"
                updated["_balance_short_tail"] = True
                updated["line_gap"] = max(cfg["line_gap"], 0.46 * cfg["size"])
            if profiles and cfg["legacy_gap"]:
                profile = profiles[min(int(cfg["legacy_space_writer"]), len(profiles) - 1)]
                gap = profile["gap"]
                if gap is not None:
                    gain = cfg["legacy_gap"]
                    updated["letter_gap"] = cfg["letter_gap"] * (1 - gain) + gain * float(np.clip(gap * cfg["size"], 0.3, 4.5))
            return paginate(engine, item | {"settings": updated}, check)

        return key, self.layout_cache.get(key, place)

    def inspection(self, item, doc, key, check):
        cfg = item["settings"]
        return self.quality_cache.get(
            (key, cfg["width_mm"]), lambda: quality(doc, cfg, cfg, check)
        )

    def timed(self, doc, cfg, key, check):
        modern = cfg["glyph_engine"] in {"phase80", "phase81", "phase90", "phase100"}
        motion_keys = tuple(subset(cfg, TIME_KEYS).values())
        if modern:
            motion_keys += (cfg["lift"],)

        def create():
            if not any(g["strokes"] for g in doc["glyphs"]):
                return blank_track(doc)
            limits = Settings(
                draw_speed_mm_s=cfg["draw_speed"],
                air_speed_mm_s=cfg["air_speed"],
                pressure_gain=cfg["pressure"],
                sweep_gain=cfg["sweep"],
                stop_gain=cfg["stop"],
                hook_gain=cfg["hook"],
            )
            if modern:
                from ..phase80.motion import Settings as MovementSettings
                from ..phase80.motion import motion as movement

                policy = None
                if cfg["glyph_engine"] in {"phase81", "phase90", "phase100"}:
                    from ..phase81.motion import Policy

                    policy = Policy()
                return movement(doc, MovementSettings(**vars(limits), lift_gain=cfg["lift"]),
                                check=check, policy=policy)
            return motion(doc, limits, check=check)

        return self.motion_cache.get((key, motion_keys), create)

    def deposited(self, track, cfg, check, *, variant_override=None):
        variant = cfg["glyph_engine"] if cfg["glyph_engine"] in {"phase80", "phase81"} else "E"
        if cfg["glyph_engine"] == "phase90":
            variant = "phase81"
        if cfg["glyph_engine"] == "phase100":
            variant = "uniform" if cfg["phase100_ink"] == "uniform" else "phase81"
        variant = variant_override or variant
        key = (track["motion_sha256"], variant, *subset(cfg, INK_KEYS).values())

        def create():
            layer = film(track, cfg["pen"], variant, width_mm=cfg["width_mm"], check=check)
            color = np.array([int(cfg["color"][i : i + 2], 16) for i in (1, 3, 5)])
            layer["pigment"] = (-np.log((color + 0.5) / 255.5) / 2.65).round(6).tolist()
            layer["ink_color"] = cfg["color"]
            return layer

        return key, self.film_cache.get(key, create)

    def painted(self, item, track, layer, key, dpi, check):
        papers = subset(item["settings"], PAPER_KEYS)
        bg = (
            sha256(item["background"].encode()).hexdigest()
            if item["background"]
            else None
        )
        return self.image_cache.get(
            (key, dpi, tuple(papers.values()), bg),
            lambda: export.print_page(item, track, layer, dpi, check),
        )

    def comparison(self, item, page_index, update, check, *, operation="compare", preset=None):
        from ..phase90.spacing import MODES

        rows = []
        active = item["settings"]["glyph_engine"]
        if preset is not None:
            overrides = preset["settings"]
            views = [(active, {}, "現在の設定"),
                     (overrides["glyph_engine"], overrides, preset["name"])]
        elif operation == "compare-import":
            views = [(active, {}, "読み込んだ字形と修正"), (active, {}, "現在のエンジンで生成")]
        elif operation == "compare-speed":
            if "phase81" not in self.shapers:
                raise ValueError("この環境では筆記速度を比較できません。")
            engine = "phase90" if active == "phase90" else "phase81"
            views = [(engine, {"draw_speed": speed}, f"{label} {speed} mm/s")
                     for label, speed in (("低速",28), ("通常",57), ("高速",93))]
        elif operation == "compare-layout":
            views = [(active, {"layout_mode": mode}, MODES[mode]) for mode in ("bounds", "fixed", "integrated")]
        elif active == "phase102" and item["settings"]["legacy_objective"] != "legacy":
            views = [(active, {"layout_mode": "fixed", "legacy_gap": 0, "legacy_objective": key}, label)
                     for key, label in OBJECTIVES.items()]
        elif active == "phase102":
            views = [
                ("phase312", {"layout_mode": "fixed"}, GLYPH_ENGINES["phase312"]),
                ("phase102", {"layout_mode": "fixed", "legacy_gap": 0}, GLYPH_ENGINES["phase102"]),
            ]
        elif active == "phase100":
            views = [("phase90", {"layout_mode": "fixed"}, GLYPH_ENGINES["phase90"]),
                     ("phase100", {"layout_mode": "fixed", "phase100_method": "direct"}, "Phase 10.0 実測"),
                     ("phase100", {"layout_mode": "fixed", "phase100_method": "neural",
                                   "phase100_writer": item["settings"]["phase100_writer"]
                                   if item["settings"]["phase100_writer"].startswith("lod-") else "lod-1"},
                      "Phase 10.0 ニューラル")]
        elif active == "phase90":
            views = [("phase81", {"layout_mode": "bounds"}, GLYPH_ENGINES["phase81"]),
                     ("phase90", {"layout_mode": "integrated"}, GLYPH_ENGINES["phase90"])]
        elif active == "phase81":
            views = [(key, {}, GLYPH_ENGINES[key]) for key in ("phase80", "phase81")]
        else:
            views = [(key, {}, GLYPH_ENGINES[key]) for key in self.shapers if key not in {"phase81", "phase90", "phase100", "phase102"}]
        for i, (key, overrides, label) in enumerate(views):
            engine = self.shapers[key]
            cfg = item["settings"] | {"glyph_engine": key} | overrides
            candidate = item | {"settings": cfg}
            if preset is not None and i == 1:
                candidate.update(preset["writers"])
            if operation == "compare-import" and i == 1:
                candidate.update(occurrences={}, library={})
            if operation == "compare-layout" or operation == "compare" and active in {"phase90", "phase100"}:
                candidate["placements"] = {}
            update(8 + i * 87 // len(views), label + "を生成")
            layout_key, (pages, _) = self.pages(candidate, check)
            if page_index >= len(pages):
                rows.append({"engine": key, "label": label, "page_count": len(pages), "image": None})
                continue
            doc = pages[page_index]
            track, _ = self.timed(doc, cfg, (layout_key, page_index), check)
            flat = key == "phase100" and operation in {"compare", "compare-preset", "compare-import"} and cfg["phase100_ink"] == "uniform"
            ink_key, (layer, _) = self.deposited(track, cfg, check, variant_override="uniform" if flat else None)
            dpi = self.config["preview_dpi"]
            image, _ = self.painted(candidate, track, layer, ink_key, dpi, check)
            rows.append({
                "engine": key, "label": label, "version": engine.version, "page_count": len(pages),
                "centerline_sha256": track["centerline_sha256"], "seconds": track_stats(track)["seconds"],
                "fallbacks": sum(
                    bool(g.get("source_study", {}).get("fallback")) if key in {"phase100", "phase102"}
                    else "kanjivg" in g["source"].lower() for g in doc["glyphs"]
                ),
                "unsupported": sum(g["source"] == "unsupported" for g in doc["glyphs"]),
                "image": "data:image/png;base64," + base64.b64encode(export.png(image, dpi)).decode("ascii"),
            })
        return {"page": page_index + 1, "renders": rows}

    def run(self, raw, page_index, operation, update, check):
        if operation == "hardware":
            if self.hardware is None:
                raise ValueError("ローカルの実機検証モードを起動してください。")
            return self.hardware.run(raw, update, check)
        if operation == "plotter":
            return simulate(self, raw, page_index, update, check)
        if operation in training_sheets.OPERATIONS:
            return training_sheets.run(self.shapers.get("phase102"), operation, raw, update, check)
        if operation in {"writer-ocr", "writer-learn"}:
            from ..phase102.profiles import learn, merge_profiles, read_image

            engine = self.shapers.get("phase102")
            if engine is None or not isinstance(raw, dict):
                raise ValueError("この環境では筆跡を学習できません。")
            if operation == "writer-ocr":
                if not engine.capabilities()["ocr"]:
                    raise ValueError("原稿OCRのモデルまたは実行依存がありません。")
                update(10, "原稿を補正しOCRで文字領域を推定")
                return read_image(raw, engine.ocr)
            update(15, "原稿のインクと対応する筆画を推定")
            learned = learn(raw, engine, check)
            if raw.get("append_to") is not None:
                learned["added"] = len(learned["profile"]["samples"])
                learned["profile"] = merge_profiles([raw["append_to"], learned["profile"]], engine)
            return learned
        if operation == "compare-preset":
            if not isinstance(raw, dict) or not isinstance(raw.get("preset"), dict):
                raise ValueError("比較する設定プリセットを指定してください。")
            item = self.normalize(raw.get("document"))
            preset = raw["preset"]
            name, settings = preset.get("name"), preset.get("settings")
            if not isinstance(name, str) or not name.strip() or len(name) > 48 or not isinstance(settings, dict):
                raise ValueError("設定プリセットの名前または設定が不正です。")
            copied = {key: settings[key] for key in (item["settings"].keys() & settings.keys()) - PRESET_PAGE_KEYS}
            payload = item | {"settings": item["settings"] | copied}
            if "writer_profiles" in preset:
                payload["writer_profiles"] = preset["writer_profiles"]
            if "writer_rules" in preset:
                payload["writer_rules"] = preset["writer_rules"]
            candidate = self.normalize(payload)
            return self.comparison(item, page_index, update, check, operation=operation,
                                   preset={"name": name, "settings": candidate["settings"], "writers": {
                                       "writer_profiles": candidate.get("writer_profiles", []),
                                       "writer_rules": candidate.get("writer_rules", {}),
                                   }})
        if operation == "component":
            if not isinstance(raw, dict):
                raise TypeError("部品転用の設定を指定してください。")
            item = self.normalize(raw["document"])
            _, (pages, _) = self.pages(item, check)
            if page_index >= len(pages):
                raise ValueError("選択中のページがありません。")
            return plan_transfer(pages[page_index], raw.get("transfer"), check)
        item = self.normalize(raw)
        cfg = item["settings"]
        engine = self.shapers[cfg["glyph_engine"]]
        if operation == "compare-import" and "imported_glyphs" not in item:
            raise ValueError("比較用のResearch Lab字形JSONを先に読み込んでください。")
        if operation in ("compare", "compare-speed", "compare-layout", "compare-import"):
            return self.comparison(item, page_index, update, check, operation=operation)
        if operation == "project":
            return (
                json_bytes(self.stamp(item)),
                "application/json",
                "plotter-project.json",
            )
        update(10, "字形生成と用紙配置")
        key, (pages, shape_hit) = self.pages(item, check)
        page_index = min(page_index, len(pages) - 1)
        doc = pages[page_index]
        page_key = (key, page_index)
        file = f"plotter-{page_index + 1:02d}"
        if operation == "svg":
            return (
                export.center_svg(doc, cfg, engine.provenance, item.get("imported_glyphs")),
                "image/svg+xml",
                file + "-center.svg",
            )
        if operation == "glyph":
            return (
                json_bytes(
                    {
                        **doc,
                        "source": engine.provenance,
                        **({"imported_glyphs": item["imported_glyphs"]} if "imported_glyphs" in item else {}),
                        "glyph_engine": engine.version,
                        "mm_per_unit": 0.1,
                        "pen_sequences": [
                            [[i, j]]
                            for i, g in enumerate(doc["glyphs"])
                            for j in range(len(g["strokes"]))
                        ],
                    }
                ),
                "application/json",
                file + "-glyphs.json",
            )
        if operation == "pdf":
            dpi = self.config["export_dpi"]

            def images():
                for i, page in enumerate(pages):
                    check()
                    update(
                        20 + round(75 * i / len(pages)),
                        f"印刷ページ {i + 1} / {len(pages)}",
                    )
                    track, _ = self.timed(page, cfg, (key, i), check)
                    ink_key, (layer, _) = self.deposited(track, cfg, check)
                    yield self.painted(item, track, layer, ink_key, dpi, check)[0]

            return (
                export.pdf(images(), cfg["width"], cfg["height"]),
                "application/pdf",
                "plotter-print.pdf",
            )
        update(35, "筆圧・速度と筆順を計算")
        track, motion_hit = self.timed(doc, cfg, page_key, check)
        check()
        if operation == "motion":
            return json_bytes(track), "application/json", file + "-motion.json"
        update(60, "筆記具と用紙を描画")
        ink_key, (layer, film_hit) = self.deposited(track, cfg, check)
        if operation == "film":
            return json_bytes(layer), "application/json", file + "-film.json"
        dpi = self.config[
            "export_dpi" if operation in {"png", "ocr"} else "preview_dpi"
        ]
        image, image_hit = self.painted(item, track, layer, ink_key, dpi, check)
        if operation == "ocr":
            update(85, "OCRの補助検査")
            expected = "".join(g["character"] for g in doc["glyphs"])
            return ocr.inspect(
                image, expected, cfg["direction"] == "vertical", self.ocr_models
            )
        binary = export.png(image, dpi)
        if operation == "png":
            return binary, "image/png", file + ".png"
        update(88, "字形・位置・運筆の品質検査")
        warnings, quality_hit = self.inspection(item, doc, page_key, check)
        warnings = warnings + motion_quality(doc, track)
        return {
            "document": doc,
            "warnings": warnings,
            "track": track,
            "film": {"pigment": layer["pigment"], "events": layer["events"]},
            "summary": track_stats(track),
            "page": page_index,
            "count": len(pages),
            "paper_mm": [cfg["width"], cfg["height"]],
            "image": "data:image/png;base64,"
            + base64.b64encode(binary).decode("ascii"),
            "cache": {
                "layout": shape_hit,
                "motion": motion_hit,
                "film": film_hit,
                "image": image_hit,
                "quality": quality_hit,
            },
            "modified": fingerprint(item),
        }
