"""Adapt Studio document jobs to the Phase 6.0 planner."""

from ..phase60.calibration import PATTERNS, pattern
from ..phase60.compiler import MODES
from ..phase60.profile import alignment, profile, tip_offset
from ..phase60.service import manifest, plan


def options_metadata(default):
    return {
        "profile": default.data(),
        "patterns": PATTERNS,
        "modes": MODES,
        "release_blockers": default.release_blockers(),
    }


def make_profile(options):
    raw = options.get("profile")
    if not isinstance(raw, dict):
        raise TypeError("機器プロファイルを選択してください。")
    raw = raw.copy()
    if options.get("anchor"):
        raw["paper_angle_deg"] = alignment(raw["paper_origin_mm"], options["anchor"])
    if options.get("offset_measurement"):
        values = options["offset_measurement"]
        raw["tip_offset_mm"] = tip_offset(values["nozzle"], values["tip"])
    return profile(raw)


def simulate(service, raw, page_index, update, check):
    if not isinstance(raw, dict) or not isinstance(raw.get("plotter"), dict):
        raise TypeError("プロッターの設定を指定してください。")
    options = raw["plotter"]
    cfg = make_profile(options)
    mode = options.get("mode", "response")
    scope = options.get("scope", "current")
    pattern_id = options.get("pattern", "")
    if (
        not isinstance(pattern_id, str)
        or (pattern_id and pattern_id not in PATTERNS)
        or scope not in ("current", "all")
    ):
        raise ValueError("ページ範囲または校正パターンを確認してください。")
    if options.get("target", "simulation") != "simulation":
        raise ValueError("実機用出力がロックされています。")
    if options.get("action") == "profile":
        return options_metadata(cfg)
    if pattern_id:
        jobs = [plan(pattern(pattern_id), cfg, mode, check)]
        jobs[0].update(page=1, filename=f"{pattern_id}.simulation.gcode")
        selected = 1
    else:
        item = service.normalize(raw["document"])
        update(9, "全ページの配置を確認")
        key, (pages, _) = service.pages(item, check)
        final = min(page_index, len(pages) - 1)
        selected = final + 1
        indices = range(len(pages)) if scope == "all" else [final]
        jobs = []
        for n, i in enumerate(indices):
            check()
            update(
                15 + int(80 * n / len(indices)), f"ページ {i + 1} の運筆と安全性検査"
            )
            track, _ = service.timed(pages[i], item["settings"], (key, i), check)
            file = f"page-{i + 1:03d}.simulation.gcode"
            if track["events"]:
                job = plan(track, cfg, mode, check)
            else:
                job = {
                    "gcode": None,
                    "stats": {"seconds": None},
                    "verification": {
                        "simulation_ok": False,
                        "release_allowed": False,
                        "warnings": [],
                        "release_blockers": cfg.release_blockers(),
                        "paper_mm": [
                            item["settings"]["width"],
                            item["settings"]["height"],
                        ],
                        "errors": [
                            {
                                "code": "no-strokes",
                                "line": 0,
                                "message": "このページに筆記経路がありません。",
                            }
                        ],
                        "timeline": [],
                    },
                    "ideal": [],
                }
            job.update(page=i + 1, filename=file)
            if i != final:
                job["ideal"] = []
                job["verification"]["timeline"] = []
            jobs.append(job)
    return {
        "schema": "potter-a1-studio/1",
        "selected": selected,
        "profile": cfg.data(),
        "manifest": manifest(jobs, cfg),
        "jobs": jobs,
    }
