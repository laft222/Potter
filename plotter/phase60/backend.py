"""A1 simulation adapter for consumers of the Studio motion contract."""

from .calibration import PATTERNS, pattern
from .compiler import MODES
from .profile import alignment, default_profile, profile, read_profile, tip_offset
from .service import manifest, plan


class A1Simulation:
    """Output remains inert and is independently verified by the Phase 6 planner."""

    def initial(self, path):
        return read_profile(path) if path else default_profile()

    def options(self, cfg):
        return {"profile": cfg.data(), "patterns": PATTERNS, "modes": MODES,
                "release_blockers": cfg.release_blockers()}

    def configure(self, options):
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

    def simulate(self, track, cfg, mode, check):
        return plan(track, cfg, mode, check)

    def calibration_track(self, key):
        return pattern(key)

    def manifest(self, jobs, cfg):
        return manifest(jobs, cfg)
