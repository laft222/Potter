"""Local test orchestration and an independently bounded cold-motion simulator."""

import base64
from collections import deque
from io import BytesIO
import re
from threading import Lock
from time import monotonic

import numpy as np
from PIL import Image

from .mock import MockA1, POSE, fixture_calibration
from .transport import BambuLAN, LIMIT
from .vision import fit, recognize

XYZ_LOW, XYZ_HIGH = (10, 10, 25), (170, 170, 150)
WORDS = re.compile(r"([XYZF])([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+))")
READONLY_MESSAGE = "実機の位置・原点・移動完了を独立確認できないため、この実機経路の運動指令はロックされています。"


def coordinate(values):
    a = np.asarray(values, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("有限のXYZを3軸指定してください。")
    return a


def speed_mm_min(value):
    f = float(value)
    if not 60 <= f <= 1200:
        raise ValueError("検証用の送り速度は60〜1,200 mm/minです。")
    return f


def target(position, values, relative=False):
    xyz = coordinate(values)
    if relative:
        if np.any(abs(xyz) > 20):
            raise ValueError("相対移動は軸ごとに20 mm以下です。")
        xyz = coordinate(position) + xyz
    if np.any(xyz < XYZ_LOW) or np.any(xyz > XYZ_HIGH):
        raise ValueError("設定した検証用範囲を超える移動です。")
    return tuple(xyz.tolist())


def plan_gcode(source, start):
    """Preflight every line before changing simulator position."""
    if not isinstance(source, str) or len(source) > 8000:
        raise ValueError("試験Gコードは8,000文字までです。")
    position = target(start, start)
    relative, feed = False, 300.0
    moves = []
    for i, line in enumerate(source.splitlines(), 1):
        tokens = line.split(";", 1)[0].strip().upper().split()
        if not tokens:
            continue
        code, args = tokens[0], tokens[1:]
        if code in {"G21", "G90", "G91"} and not args:
            if code != "G21":
                relative = code == "G91"
            continue
        if code not in {"G0", "G1"} or not args:
            raise ValueError(f"{i}行目は試験用の移動命令ではありません。")
        axes = {}
        for token in args:
            valid = WORDS.fullmatch(token)
            if not valid or valid[1] in axes:
                raise ValueError(f"{i}行目のXY Z F指定を確認してください。")
            axes[valid[1]] = float(valid[2])
        feed = speed_mm_min(axes.pop("F", feed))
        if not axes:
            continue
        xyz = [axes.get(axis, 0 if relative else position[j]) for j, axis in enumerate("XYZ")]
        position = target(position, xyz, relative)
        moves.append((position, feed))
        if len(moves) > 120:
            raise ValueError("試験パスは120移動までです。")
    if not moves:
        raise ValueError("試験パスに移動がありません。")
    return moves


def encode(frame):
    return "data:image/jpeg;base64," + base64.b64encode(frame).decode()


def decode(value):
    if not isinstance(value, str) or len(value) > LIMIT * 4 // 3 + 40:
        raise ValueError("検査画像は3 MB以下にしてください。")
    header, _, body = value.partition(",")
    if header not in ("data:image/jpeg;base64", "data:image/png;base64", "data:image/webp;base64"):
        raise ValueError("JPEG・PNG・WebPを指定してください。")
    return base64.b64decode(body, validate=True)


def open_image(raw):
    try:
        with Image.open(BytesIO(raw)) as image:
            if not 80 <= min(image.size) <= max(image.size) <= 4096 or image.width * image.height > 8_000_000:
                raise ValueError("画像の解像度が範囲外です。")
            return image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("画像を読み取れません。") from exc


def finite_z(value):
    value = float(value)
    if not -3 <= value <= 30:
        raise ValueError("用紙面高さが範囲外です。")
    return value


class Lab:
    def __init__(self, allowed_ip=None):
        self.allowed_ip = allowed_ip
        self.backend = MockA1()
        self.logs = deque(maxlen=16)
        self.lock = Lock()
        self.started = monotonic()

    def close(self):
        with self.lock:
            self.backend.close()

    def _record(self, action, state):
        self.logs.append({"s": round(monotonic() - self.started, 2), "action": action, "state": state})

    def run(self, raw, update, check):
        if not isinstance(raw, dict):
            raise ValueError("実機検証の操作を指定してください。")
        action = raw.get("action")
        if not isinstance(action, str) or action not in {
            "connect", "disconnect", "status", "light", "frame", "move", "home", "level", "stop",
            "gcode", "capture", "calibrate", "recognize", "fixture", "ftps",
        }:
            raise ValueError("未対応の実機検証操作です。")
        with self.lock:
            check()
            update(10, "実機検証 · " + action)
            try:
                result = self.dispatch(action, raw, check)
            except (ValueError, KeyError, TypeError, TimeoutError, OSError, ImportError) as exc:
                self._record(action, "failed")
                if isinstance(exc, ImportError):
                    raise ValueError("実機LAN接続には paho-mqtt をインストールしてください。") from exc
                if isinstance(exc, (TimeoutError, OSError)):
                    raise ValueError("通信または画像がタイムアウト・切断されました。") from exc
                raise
            self._record(action, "ok")
            return result | {"log": list(self.logs)}

    def dispatch(self, action, raw, check):
        if action in ("connect", "disconnect"):
            if action == "connect" and raw.get("mode") == "live":
                if not self.allowed_ip:
                    raise ValueError("Studio起動時に接続先のIPを明示してください。")
                new = BambuLAN(self.allowed_ip, raw)
                try:
                    status = new.status()
                except BaseException:
                    new.close()
                    raise
            else:
                new = MockA1()
                status = new.status()
            self.backend.close()
            self.backend = new
            return {"status": status}
        backend = self.backend
        if action == "status":
            return {"status": backend.status()}
        if action == "light":
            if type(raw.get("on")) is not bool:
                raise ValueError("照明の状態を指定してください。")
            return backend.light(raw["on"])
        if action == "ftps":
            if isinstance(backend, MockA1):
                return {"accepted": True, "completion": "simulated read-only PWD"}
            return backend.ftps()
        if action == "frame":
            start = monotonic()
            data = backend.camera()
            image = open_image(data)
            return {"image": encode(data), "size": list(image.size),
                    "transport_latency_s": monotonic() - start,
                    "source": "mock" if isinstance(backend, MockA1) else "live",
                    "pose": list(backend.xyz) if isinstance(backend, MockA1) else None}
        if action == "calibrate":
            return {"calibration": fit(raw["calibration"]).export()}
        if action == "recognize":
            model = fit(raw["calibration"]) if raw.get("calibration") else None
            if model and model.fixture_only and (
                not isinstance(backend, MockA1) or raw.get("image_source") != "mock"
            ):
                raise ValueError("模擬校正は模擬画像にだけ使用できます。")
            pose = coordinate(raw["pose"]) if raw.get("pose") is not None else None
            plane = finite_z(raw["plane_z"]) if raw.get("plane_z") is not None else None
            answer = recognize(open_image(decode(raw["image"])), model, pose=pose, plane_z=plane)
            return {"paper": answer, "pose_provenance": "operator-declared" if pose is not None else "unknown"}
        if not isinstance(backend, MockA1):
            raise ValueError(READONLY_MESSAGE)
        if action == "fixture":
            return {"calibration_input": fixture_calibration(), "image": encode(backend.camera()),
                    "size": [720,480], "pose": list(backend.xyz), "source": "mock"}
        if action == "stop":
            return backend.stop() | {"status": backend.status()}
        if raw.get("cold_confirmed") is not True:
            raise ValueError("冷間・ホルダーなしを確認してください。")
        if action == "home":
            return backend.home() | {"status": backend.status()}
        if not backend.homed:
            raise ValueError("先に原点復帰してください。")
        if action == "level":
            return backend.level() | {"status": backend.status()}
        if action == "gcode":
            moves = plan_gcode(raw["gcode"], backend.xyz)
            try:
                for xyz, feed in moves:
                    check()
                    backend.move(xyz, feed)
            except BaseException:
                backend.stop()
                raise
            return {"accepted": True, "completion": "simulated", "moves": len(moves), "status": backend.status()}
        destination = target(backend.xyz, raw["xyz"], raw.get("relative") is True) if action == "move" else POSE
        move = backend.move(destination, speed_mm_min(raw.get("feed", 300)))
        if action == "move":
            return move | {"status": backend.status()}
        try:
            check()
            if move["completion"] != "simulated-coordinate-observed" or move["complete_s"] < move["accept_s"] or backend.xyz != destination:
                raise ValueError("動作完了とXYZの一致を確認できませんでした。")
            image = backend.camera()
            captured_at = monotonic()
            check()
            calibration = fit(raw["calibration"]) if raw.get("calibration") else None
            paper = recognize(open_image(image), calibration, pose=backend.xyz,
                              plane_z=finite_z(raw.get("plane_z", 0.35)))
        except BaseException:
            backend.stop()
            raise
        return {"move": move, "capture_s": captured_at, "image": encode(image), "paper": paper,
                "size": [720, 480], "pose": list(backend.xyz), "pose_provenance": "simulated",
                "source": "mock", "status": backend.status()}
