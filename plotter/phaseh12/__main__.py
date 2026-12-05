"""Reproduce the H1.2 simulated-image checks without a connected printer."""

import argparse
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageDraw

from .mock import MockA1, POSE, fixture_calibration
from .vision import fit, recognize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/phaseH1.2"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    fixture = MockA1()
    calibration = fit(fixture_calibration())
    rows = []
    for name, angle, origin, occlusion, pose in (
        ("reference", 11, (39, 40), False, POSE),
        ("repositioned", -17, (28, 64), False, POSE),
        ("covered", 11, (39, 40), True, POSE),
        ("wrong-bed-position", 11, (39, 40), False, (90, 91, 35)),
    ):
        fixture.xyz = pose
        raw = fixture.frame(angle, origin, occlusion)
        (out / (name + ".jpg")).write_bytes(raw)
        image = Image.open(BytesIO(raw)).convert("RGB")
        try:
            result = recognize(image, calibration, pose=pose, plane_z=.35)
            draw = ImageDraw.Draw(image)
            for line in result["grid_px"]:
                draw.line([tuple(p) for p in line], fill="#61bed9")
            outline = [tuple(p) for p in result["corners_px"]]
            draw.line(outline + outline[:1], fill="#efa439", width=3)
            compact = {key: result[key] for key in ("machine", "confidence", "reason")}
        except ValueError as exc:
            compact = {"machine": None, "reason": str(exc)}
        if name in {"reference", "repositioned"}:
            image.save(out / (name + "-overlay.png"))
        rows.append({"case": name, "truth_mm": {"origin": origin, "width": 105, "height": 72},
                     "truth_deg": angle, **compact})
    (out / "metrics.json").write_text(json.dumps(
        {"source": "simulated", "calibration": calibration.export(), "cases": rows},
        ensure_ascii=False, indent=2,
    ) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
