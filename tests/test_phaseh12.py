from copy import deepcopy
from email.message import Message
from io import BytesIO
import json
import struct
from time import monotonic
import unittest

from PIL import Image
from plotter.phaseh12.control import Lab, plan_gcode
from plotter.phaseh12.mock import MockA1, POSE, fixture_calibration
from plotter.phaseh12.transport import PinnedTLS, jpeg_frame, lan_ip
from plotter.phaseh12.vision import fit, recognize
from plotter.studio.server import handler
from types import SimpleNamespace


def image(**options):
    return Image.open(BytesIO(MockA1().frame(**options)))


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.raw = fixture_calibration()
        self.cal = fit(self.raw)

    def test_move_paper_without_moving_reference(self):
        for angle, position in ((11, (39, 40)), (-17, (28, 64)), (23, (51, 27))):
            with self.subTest(angle=angle):
                m = recognize(image(angle=angle, origin=position), self.cal, pose=POSE, plane_z=.35)["machine"]
                self.assertAlmostEqual(m["width_mm"], 105, delta=1)
                self.assertAlmostEqual(m["height_mm"], 72, delta=1)
                self.assertAlmostEqual(m["angle_deg"], angle, delta=.6)
                for known, estimated in zip(position, m["origin_mm"], strict=True):
                    self.assertAlmostEqual(known, estimated, delta=1)
                self.assertFalse(m["pen_reach_verified"])
        self.assertLess(self.cal.holdout_max_mm, 1e-8)
        self.assertAlmostEqual(fit(self.cal.export()).holdout_max_mm, self.cal.holdout_max_mm)

    def test_unsafe_or_incomplete_calibration_withholds_machine_xy(self):
        for kwargs in ({"pose": None, "plane_z": .35}, {"pose": (90,91,35), "plane_z":.35},
                       {"pose": POSE, "plane_z": .6}):
            self.assertIsNone(recognize(image(), self.cal, **kwargs)["machine"])
        corrupt = deepcopy(self.raw)
        corrupt["holdout_mm"][0][0] += 10
        self.assertIsNone(recognize(image(), fit(corrupt), pose=POSE, plane_z=.35)["machine"])
        with self.assertRaisesRegex(ValueError, "四辺"):
            recognize(image(occlusion=True))
        with self.assertRaises(ValueError):
            fit(self.raw | {"source":"removable-sheet"})
        with self.assertRaisesRegex(ValueError, "検査点"):
            fit(self.raw | {"holdout_px": self.raw["pixel"][:3]})
        self.assertIsNone(recognize(image())["machine"])


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.lab = Lab()

    def run_lab(self, action, **payload):
        return self.lab.run({"action":action, **payload}, lambda *_: None, lambda: None)

    def test_capture_orders_move_completion_and_frame(self):
        with self.assertRaisesRegex(ValueError, "原点復帰"):
            self.run_lab("capture", cold_confirmed=True)
        with self.assertRaisesRegex(ValueError, "冷間"):
            self.run_lab("home")
        self.run_lab("home", cold_confirmed=True)
        self.run_lab("level", cold_confirmed=True)
        data = self.run_lab("capture", cold_confirmed=True, calibration=fixture_calibration())
        self.assertLessEqual(data["move"]["accept_s"], data["move"]["complete_s"])
        self.assertLessEqual(data["move"]["complete_s"], data["capture_s"])
        self.assertIsNotNone(data["paper"]["machine"])
        self.assertEqual(data["source"], "mock")
        self.run_lab("stop")
        self.assertFalse(self.run_lab("status")["status"]["homed"])

    def test_no_partial_path_before_validation(self):
        self.run_lab("home", cold_confirmed=True)
        for unsafe in ("M104 S200", "G28", "G1 X40 E1", "G1 X999", "G1 X20 X30", "G1 X40 F99999"):
            with self.subTest(unsafe=unsafe), self.assertRaises(ValueError):
                self.run_lab("gcode", cold_confirmed=True, gcode="G1 X30\n"+unsafe)
        self.assertEqual(self.lab.backend.events, [])
        self.assertEqual(plan_gcode("G21\nG91\nG1 X5 Z3 F200", (30,40,35)), [((35,40,38),200)])
        self.assertEqual(self.run_lab("gcode", cold_confirmed=True, gcode="G1 X50")["moves"], 1)

    def test_live_dispatch_cannot_move(self):
        self.lab.backend = object()
        for action in ("move", "stop", "home", "level", "capture", "gcode", "fixture"):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "ロック"):
                self.run_lab(action, cold_confirmed=True)

    def test_hardware_api_rejects_unapproved_origin_and_host(self):
        Handler = handler(SimpleNamespace(hardware=self.lab), None)
        body = json.dumps({"operation":"hardware", "project":{"action":"status"}}).encode()
        for invalid in ({"Origin":"https://example.com"}, {"Host":"example.com"}):
            instance = object.__new__(Handler)
            instance.headers = Message()
            for key, value in {"Host":"127.0.0.1:3059", "Content-Type":"application/json",
                               "Content-Length":str(len(body)), **invalid}.items():
                instance.headers[key] = value
            instance.client_address = ("127.0.0.1", 45000)
            instance.server = SimpleNamespace(server_port=3059)
            instance.path = "/api/jobs"
            instance.rfile = BytesIO(body)
            replies = []
            instance.json = lambda status, data: replies.append((status, data))
            instance.do_POST()
            self.assertEqual(replies[0][0], 403)


class TransportTests(unittest.TestCase):
    def test_camera_reads_fragmented_frames_and_rejects_bad_length(self):
        class Socket:
            def __init__(self, data):
                self.file = BytesIO(data)

            def settimeout(self, _):
                pass

            def recv(self, size):
                return self.file.read(min(size, 19))

        raw = MockA1().camera()
        self.assertEqual(jpeg_frame(Socket(struct.pack("<4I", len(raw), 0, 0, 0) + raw),
                                    monotonic() + 2), raw)
        with self.assertRaisesRegex(ValueError, "フレーム長"):
            jpeg_frame(Socket(struct.pack("<4I", 4_000_000, 0, 0, 0)), monotonic() + 2)
        with self.assertRaises(OSError):
            jpeg_frame(Socket(struct.pack("<4I", len(raw), 0, 0, 0) + raw[:-1]), monotonic() + 2)

    def test_private_ipv4_and_tls_context(self):
        self.assertEqual(lan_ip("192.168.0.10"), "192.168.0.10")
        for value in ("8.8.8.8", "127.0.0.1", "::1", "printer.local"):
            with self.assertRaises(ValueError):
                lan_ip(value)
        self.assertEqual(PinnedTLS("a" * 64).fingerprint, "a" * 64)
