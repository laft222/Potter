"""Restricted, local transport. The real backend exposes observation and lighting only."""

from collections import deque
from contextlib import closing
from hashlib import sha256
from ftplib import FTP_TLS, all_errors
from ipaddress import IPv4Address, IPv4Network
import json
import re
import socket
import ssl
import struct
from threading import Condition
from time import monotonic
from uuid import uuid4

from PIL import Image
from io import BytesIO

LAN = tuple(map(IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16")))
LIMIT = 3_000_000


def lan_ip(value):
    try:
        address = IPv4Address(value)
    except (ValueError, TypeError) as exc:
        raise ValueError("機器のプライベートIPv4アドレスを指定してください。") from exc
    if not any(address in domain for domain in LAN):
        raise ValueError("機器は私設LANのIPv4アドレスに限定します。")
    return str(address)


class PinnedTLS(ssl.SSLContext):
    def __new__(cls, fingerprint):
        obj = super().__new__(cls, ssl.PROTOCOL_TLS_CLIENT)
        obj.check_hostname = False
        obj.verify_mode = ssl.CERT_NONE
        obj.minimum_version = ssl.TLSVersion.TLSv1_2
        obj.fingerprint = fingerprint
        return obj

    def wrap_socket(self, sock, *args, **kwargs):
        # Validate the certificate on this socket before a LAN credential is sent.
        kwargs["do_handshake_on_connect"] = True
        wrapped = super().wrap_socket(sock, *args, **kwargs)
        cert = wrapped.getpeercert(binary_form=True)
        if not cert or sha256(cert).hexdigest() != self.fingerprint:
            wrapped.close()
            raise ssl.SSLError("証明書のSHA-256が一致しません。")
        return wrapped


def take(sock, count, deadline):
    chunks = bytearray()
    while len(chunks) < count:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("カメラ応答がタイムアウトしました。")
        sock.settimeout(remaining)
        chunk = sock.recv(min(65536, count - len(chunks)))
        if not chunk:
            raise OSError("カメラ接続が終了しました。")
        chunks.extend(chunk)
    return bytes(chunks)


def jpeg_frame(sock, deadline):
    (size, *_) = struct.unpack("<4I", take(sock, 16, deadline))
    if not 32 <= size <= LIMIT:
        raise ValueError("カメラフレーム長が範囲外です。")
    jpeg = take(sock, size, deadline)
    if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
        raise ValueError("JPEGフレームが不正です。")
    with Image.open(BytesIO(jpeg)) as image:
        if image.format != "JPEG" or not 80 <= min(image.size) <= max(image.size) <= 4096:
            raise ValueError("カメラ画像の解像度が範囲外です。")
        image.verify()
    return jpeg


class BambuLAN:
    """MQTT/TLS status and light plus A1/P1 JPEG snapshot over TLS."""

    available = ("status", "camera", "light", "ftps")

    def __init__(self, allowed_ip, raw):
        self.ip = lan_ip(allowed_ip)
        serial, code, pin = (raw.get(k, "") for k in ("serial", "access_code", "certificate"))
        if not isinstance(serial, str) or not re.fullmatch(r"[A-Z0-9]{8,28}", serial):
            raise ValueError("機器のシリアル番号を確認してください。")
        if not isinstance(code, str) or not re.fullmatch(r"[A-Za-z0-9]{8}", code):
            raise ValueError("LANアクセスコードは8文字で入力してください。")
        if not isinstance(pin, str) or not re.fullmatch(r"[0-9A-Fa-f]{64}", pin):
            raise ValueError("TLS証明書のSHA-256を64桁の16進数で入力してください。")
        camera_pin = raw.get("camera_certificate") or pin
        if not isinstance(camera_pin, str) or not re.fullmatch(r"[0-9A-Fa-f]{64}", camera_pin):
            raise ValueError("カメラ証明書のSHA-256を確認してください。")
        import paho.mqtt.client as mqtt

        self.serial, self.code = serial, code
        self.camera_tls = PinnedTLS(camera_pin.lower())
        self.mqtt_pin = pin.lower()
        self.condition = Condition()
        self.reports = deque(maxlen=80)
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="potter-h12-" + uuid4().hex[:10],
                                  reconnect_on_failure=False)
        self.client.username_pw_set("bblp", code)
        self.client.tls_set_context(PinnedTLS(self.mqtt_pin))
        # The connection authenticates by leaf pin before MQTT sends any credential.
        self.client.tls_insecure_set(True)
        self.client.connect_timeout = 4
        self.client.on_connect = self._on_connect
        self.client.on_subscribe = self._on_subscribe
        self.client.on_message = self._on_message
        self.client.on_disconnect = self._disconnect
        self.ready, self.failed = False, False
        try:
            self.client.connect(self.ip, 8883, keepalive=20)
            self.client.loop_start()
            with self.condition:
                if not self.condition.wait_for(lambda: self.ready or self.failed, timeout=5) or not self.ready:
                    raise TimeoutError()
        except (TimeoutError, OSError, RuntimeError) as exc:
            self.close()
            raise ValueError("MQTT接続を確認できません。IP・LANモード・アクセスコード・証明書を確認してください。") from exc

    def _on_connect(self, client, _data, _flags, reason, _props):
        if reason.is_failure:
            with self.condition:
                self.failed = True
                self.condition.notify_all()
        else:
            client.subscribe(f"device/{self.serial}/report", qos=0)

    def _on_subscribe(self, _client, _data, _mid, reasons, _props):
        with self.condition:
            self.ready = bool(reasons) and not any(reason.is_failure for reason in reasons)
            self.failed = not self.ready
            self.condition.notify_all()

    def _disconnect(self, _client, _data, _flags, _reason, _props):
        with self.condition:
            self.ready, self.failed = False, True
            self.condition.notify_all()

    def _on_message(self, _client, _data, message):
        if message.retain or len(message.payload) > 240_000:
            return
        try:
            parsed = json.loads(message.payload)
        except (UnicodeError, ValueError, RecursionError):
            return
        if isinstance(parsed, dict):
            with self.condition:
                self.reports.append((monotonic(), parsed))
                self.condition.notify_all()

    def close(self):
        self.client.disconnect()
        self.client.loop_stop()
        self.code = ""

    def exchange(self, section, command, response, **params):
        sequence = str(uuid4().int % 2_147_483_647)
        with self.condition:
            if not self.ready:
                raise ValueError("通信が切断されました。再接続してください。")
            since = monotonic()
            sent = self.client.publish(f"device/{self.serial}/request", json.dumps({
                section: {"sequence_id": sequence, "command": command, **params},
            }))
            if sent.rc != 0:
                raise ValueError("MQTT送信に失敗しました。")
            deadline = since + 4.0
            while self.ready and monotonic() < deadline:
                for moment, payload in reversed(self.reports):
                    if moment < since:
                        break
                    for key in response[0]:
                        row = payload.get(key)
                        if isinstance(row, dict) and row.get("command") == response[1] and (
                            not response[2] or str(row.get("sequence_id")) == sequence
                        ):
                            return row
                self.condition.wait(max(0, deadline - monotonic()))
        raise ValueError("機器応答を確認できません。待機状態と通信設定を確認してください。")

    def status(self):
        state = self.exchange("pushing", "pushall", (("print",), "push_status", False))
        version = None
        try:
            record = self.exchange("info", "get_version", (("info",), "get_version", True))
            modules = record.get("module")
            if isinstance(modules, list):
                version = next((m.get("sw_ver") for m in modules if isinstance(m, dict) and m.get("name") in {"ota", "mc"}), None)
        except ValueError:
            pass
        if not isinstance(version, str) or not re.fullmatch(r"[0-9.]{3,32}", version):
            version = None
        return {"type": "live", "xyz": None, "homed": None, "levelled": None,
                "reported_state": safe_state(state.get("gcode_state")), "firmware": version,
                "nozzle_c": safe_temperature(state.get("nozzle_temper")),
                "bed_c": safe_temperature(state.get("bed_temper")), "capabilities": list(self.available)}

    def light(self, enabled):
        reply = self.exchange("system", "ledctrl", (("system",), "ledctrl", True),
                              led_node="chamber_light", led_mode="on" if enabled else "off",
                              led_on_time=500, led_off_time=500, loop_times=1, interval_time=1000)
        if reply.get("result") != "success":
            raise ValueError("照明指令が承認されませんでした。設定と機器の応答を確認してください。")
        return {"accepted": True, "completion": "unverified"}

    def ftps(self):
        # Implicit FTPS. Verify the certificate on the control socket before LOGIN.
        try:
            with closing(socket.create_connection((self.ip, 990), timeout=4)) as raw:
                with PinnedTLS(self.mqtt_pin).wrap_socket(raw, server_hostname=self.ip) as secure:
                    client = FTP_TLS()
                    client.sock = secure
                    client.host = self.ip
                    client.file = secure.makefile("r", encoding=client.encoding)
                    try:
                        client.getresp()
                        client.login("bblp", self.code)
                        client.pwd()
                    finally:
                        client.close()
        except all_errors as exc:
            raise ValueError("FTPSの認証または証明書を確認できません。") from exc
        return {"accepted": True, "completion": "read-only PWD"}

    def camera(self):
        deadline = monotonic() + 8
        try:
            with closing(socket.create_connection((self.ip, 6000), timeout=4)) as raw:
                with self.camera_tls.wrap_socket(raw, server_hostname=self.ip) as sock:
                    auth = struct.pack("<4I32s32s", 0x40, 0x3000, 0, 0, b"bblp", self.code.encode("ascii"))
                    sock.sendall(auth)
                    return jpeg_frame(sock, deadline)
        except OSError as exc:
            raise ValueError("カメラ接続を確認できません。Liveview、証明書、同時視聴を確認してください。") from exc


def safe_state(value):
    return value if isinstance(value, str) and re.fullmatch(r"[A-Z_]{1,20}", value) else None


def safe_temperature(value):
    return value if type(value) in (int, float) and -30 <= value <= 400 else None
