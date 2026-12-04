"""Adapt Studio document jobs to the Phase 6.0 planner."""

from typing import Protocol


class MachineSimulation(Protocol):
    """Machine-specific configuration and planning, without transport."""

    def initial(self, path): ...
    def options(self, cfg): ...
    def configure(self, options): ...
    def calibration_track(self, key): ...
    def simulate(self, track, cfg, mode, check): ...
    def manifest(self, jobs, cfg): ...


def simulate(service, raw, page_index, update, check):
    if not isinstance(raw, dict) or not isinstance(raw.get("plotter"), dict):
        raise TypeError("プロッターの設定を指定してください。")
    options = raw["plotter"]
    if options.get("target", "simulation") != "simulation":
        raise ValueError("実機用出力がロックされています。")
    machine = service.machine
    cfg = machine.configure(options)
    metadata = machine.options(cfg)
    mode = options.get("mode", "response")
    scope = options.get("scope", "current")
    pattern_id = options.get("pattern", "")
    if (
        not isinstance(pattern_id, str)
        or (pattern_id and pattern_id not in metadata["patterns"])
        or scope not in ("current", "all")
    ):
        raise ValueError("ページ範囲または校正パターンを確認してください。")
    if options.get("action") == "profile":
        return metadata
    if pattern_id:
        jobs = [machine.simulate(machine.calibration_track(pattern_id), cfg, mode, check)]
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
                job = machine.simulate(track, cfg, mode, check)
            else:
                job = {
                    "gcode": None,
                    "stats": {"seconds": None},
                    "verification": {
                        "simulation_ok": False,
                        "release_allowed": False,
                        "warnings": [],
                        "release_blockers": metadata["release_blockers"],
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
        "profile": metadata["profile"],
        "manifest": machine.manifest(jobs, cfg),
        "jobs": jobs,
    }
