"""Generate and verify simulation-only A1 mini plotter G-code without a device connection."""

import argparse
import json
from pathlib import Path

from ..data import atomic_bytes
from .calibration import PATTERNS, pattern
from .compiler import MODES, track_for
from .profile import alignment, read_profile, tip_offset
from .service import dumps, manifest, plan
from .verify import summarize, validate


def write(path, value):
    atomic_bytes(path, dumps(value).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--input", metavar="JSON", type=Path, nargs="+", help="ordered page files"
    )
    group.add_argument("--verify", type=Path)
    group.add_argument("--pattern", choices=PATTERNS)
    group.add_argument(
        "--calibration", type=Path, help="apply measured registration fields from JSON"
    )
    parser.add_argument("--profile", type=Path, default=Path("phase60.toml"))
    parser.add_argument("--mode", choices=MODES, default="response")
    parser.add_argument("--out", type=Path, default=Path("runs/phase6.0"))
    parser.add_argument(
        "--target", choices=("simulation", "machine"), default="simulation"
    )
    args = parser.parse_args()
    try:
        cfg = read_profile(args.profile)
        if args.target == "machine":
            raise ValueError(
                "実機用出力がロックされています。 " + " ".join(cfg.release_blockers())
            )
        if args.calibration:
            from .profile import profile

            raw = json.loads(args.calibration.read_text(encoding="utf-8"))
            data = cfg.data()
            for key in (
                "surface_points",
                "force_table",
                "ink_table",
                "measurement",
                "firmware",
                "holder",
            ):
                if key in raw:
                    data[key] = raw[key]
            if "paper_origin_mm" in raw and "paper_x_marker_mm" in raw:
                data["paper_origin_mm"] = raw["paper_origin_mm"]
                data["paper_angle_deg"] = alignment(
                    raw["paper_origin_mm"], raw["paper_x_marker_mm"]
                )
            if "nozzle_xyz_mm" in raw and "tip_xyz_mm" in raw:
                data["tip_offset_mm"] = tip_offset(
                    raw["nozzle_xyz_mm"], raw["tip_xyz_mm"]
                )
            write(args.out / "calibrated-profile.json", profile(data).data())
            return
        if args.verify:
            report = validate(args.verify.read_text(encoding="utf-8"), cfg)
            write(
                args.out / "verification.json",
                {"stats": summarize(report, cfg), **report},
            )
            if not report["simulation_ok"]:
                raise ValueError(
                    "G-code検証でエラーを検出しました。verification.jsonを確認してください。"
                )
            return
        tracks = (
            [pattern(args.pattern)]
            if args.pattern
            else (
                track_for(json.loads(path.read_text(encoding="utf-8")))
                for path in args.input
            )
        )
        jobs = []
        for i, track in enumerate(tracks, 1):
            job = plan(track, cfg, args.mode)
            job["page"] = i
            job["filename"] = f"page-{i:03d}-{job['gcode_sha256'][:8]}.simulation.gcode"
            jobs.append(job)
            if job["gcode"]:
                atomic_bytes(args.out / job["filename"], job["gcode"].encode("ascii"))
            write(args.out / f"page-{i:03d}-report.json", job)
        write(args.out / "manifest.json", manifest(jobs, cfg))
        if any(not j["verification"]["simulation_ok"] for j in jobs):
            raise ValueError(
                "安全性検査に失敗したページがあります。レポートを確認してください。"
            )
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
