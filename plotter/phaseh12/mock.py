"""Deterministic cold-machine fixture. Coordinates and camera results are simulated."""

from io import BytesIO
from math import cos, sin, radians
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw

from .vision import transform

SIZE = (720, 480)
POSE = (90.0, 90.0, 35.0)
BED_TO_PIXEL = np.array([[3.14, .47, 42], [.18, 2.27, 39], [.00078, .00113, 1.0]])
FIT = [[8, 12], [166, 12], [15, 167], [166, 165], [88, 82], [35, 105]]
CHECK = [[43, 32], [140, 135], [90, 145]]


def fixture_calibration():
    return {"size": SIZE, "pose": POSE, "plane_z": 0.35, "source": "measured-plane", "fixture_only": True,
            "pixel": transform(BED_TO_PIXEL, FIT).tolist(), "machine": FIT,
            "holdout_px": transform(BED_TO_PIXEL, CHECK).tolist(), "holdout_mm": CHECK}


def fixture_paper(angle=11., origin=(39, 40), size=(105, 72)):
    a = radians(angle)
    w, h = size
    q = np.array([[0, 0], [w, 0], [w, h], [0, h]]) @ [[cos(a), sin(a)], [-sin(a), cos(a)]] + origin
    return q


class MockA1:
    available = ("status", "camera", "light", "move", "home", "level", "stop", "gcode", "capture", "ftps")

    def __init__(self):
        self.xyz = (90.0, 90.0, 35.0)
        self.homed, self.levelled, self.lit = False, False, True
        self.events = []

    def status(self):
        return {"type": "mock", "xyz": list(self.xyz), "homed": self.homed, "levelled": self.levelled,
                "reported_state": "IDLE", "firmware": None, "nozzle_c": 22, "bed_c": 22,
                "capabilities": list(self.available)}

    def light(self, enabled):
        self.lit = enabled
        return {"accepted": True, "completion": "simulated"}

    def move(self, xyz, speed):
        accepted = monotonic()
        self.xyz = xyz
        self.events.append(("move", xyz, speed))
        return {"accepted": True, "completion": "simulated-coordinate-observed", "xyz": list(xyz),
                "accept_s": accepted, "complete_s": monotonic()}

    def home(self):
        self.homed, self.levelled = True, False
        self.xyz = (12.0, 12.0, 35.0)
        return {"accepted": True, "completion": "simulated"}

    def level(self):
        self.levelled = True
        return {"accepted": True, "completion": "simulated"}

    def stop(self):
        self.homed, self.levelled = False, False
        return {"accepted": True, "completion": "simulated; rehome required"}

    def close(self):
        pass

    def camera(self):
        return self.frame()

    def frame(self, angle=11., origin=(39, 40), occlusion=False):
        image = Image.new("RGB", SIZE, (43, 52, 57))
        pen = ImageDraw.Draw(image)
        dy = (self.xyz[1] - POSE[1]) * 0.5
        h = BED_TO_PIXEL.copy()
        h[1, 2] += dy
        bed = transform(h, [[0, 0], [179, 0], [179, 179], [0, 179]])
        pen.polygon([tuple(p) for p in bed], fill=(70, 77, 82))
        corners = transform(h, fixture_paper(angle, origin))
        pen.polygon([tuple(p) for p in corners], fill=(243, 242, 235) if self.lit else (154, 156, 153))
        if occlusion:
            x, y = corners[0]
            pen.rectangle((x-20,y-20,x+75,y+65), fill=(55,58,62))
        buf = BytesIO()
        image.save(buf, "JPEG", quality=92)
        return buf.getvalue()
