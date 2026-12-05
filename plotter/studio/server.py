"""Same-origin Studio API and a bounded queue of cancellable document work."""

import json
import logging
import re
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4

from ..phase104.jobs import OPERATIONS as SHEET_OPERATIONS
from .service import json_bytes

WEB = Path(__file__).with_name("web")
STATIC = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/timeline.js": ("timeline.js", "text/javascript"),
    "/training-sheet.js": ("training-sheet.js", "text/javascript"),
    "/writer.js": ("writer.js", "text/javascript"),
    "/editor.js": ("editor.js", "text/javascript"),
    "/hardware.js": ("hardware.js", "text/javascript"),
    "/plotter.js": ("plotter.js", "text/javascript"),
    "/job-stream.js": ("job-stream.js", "text/javascript"),
}
OPERATIONS = {
    *SHEET_OPERATIONS,
    "preview",
    "compare",
    "compare-speed",
    "compare-layout",
    "compare-preset",
    "compare-import",
    "writer-ocr",
    "writer-learn",
    "component",
    "project",
    "png",
    "svg",
    "pdf",
    "glyph",
    "motion",
    "film",
    "ocr",
    "plotter",
    "hardware",
}
JOB_PATH = re.compile(r"/api/jobs/([a-f0-9]{32})(/result)?")
LOG = logging.getLogger(__name__)


class Cancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    state: str = "queued"
    percent: int = 0
    stage: str = "待機中"
    error: str | None = None
    data: object = None
    touched: float = field(default_factory=monotonic)
    stop: Event = field(default_factory=Event)

    def check(self):
        if self.stop.is_set():
            raise Cancelled()


class Jobs:
    def __init__(self, service):
        self.service = service
        self.pool = ThreadPoolExecutor(
            max_workers=service.config["workers"], thread_name_prefix="studio"
        )
        self.rows = OrderedDict()
        self.lock = Lock()

    def close(self):
        with self.lock:
            for job in self.rows.values():
                job.stop.set()
        self.pool.shutdown(wait=True, cancel_futures=True)

    def submit(self, raw):
        operation = raw.get("operation", "preview")
        page = raw.get("page", 0)
        if (
            not isinstance(operation, str)
            or operation not in OPERATIONS
            or type(page) is not int
            or not 0 <= page < 200
        ):
            raise ValueError("出力形式かページ番号が不正です。")
        with self.lock:
            active = sum(r.state in {"queued", "running"} for r in self.rows.values())
            if active >= 7:
                return None
            old = [
                k for k, r in self.rows.items() if r.state not in {"queued", "running"}
            ]
            for key in old:
                if monotonic() - self.rows[key].touched > 300 or len(self.rows) >= 16:
                    del self.rows[key]
            job = Job(uuid4().hex)
            self.rows[job.id] = job
        self.pool.submit(self.work, job, raw.get("project"), page, operation)
        return job

    def work(self, job, item, page, operation):
        def update(percent, stage):
            job.check()
            with self.lock:
                job.state, job.percent, job.stage = "running", percent, stage

        try:
            update(2, "入力を確認")
            data = self.service.run(item, page, operation, update, job.check)
            job.check()
            if not isinstance(data, tuple):
                data = json_bytes(data), "application/json", None
            with self.lock:
                job.check()
                job.state, job.percent, job.stage = "done", 100, "完了"
                job.data = data
                job.touched = monotonic()
        except Cancelled:
            with self.lock:
                job.state, job.stage, job.touched = (
                    "cancelled",
                    "中止しました",
                    monotonic(),
                )
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            with self.lock:
                job.state, job.error, job.touched = "error", str(exc), monotonic()
        except Exception:
            LOG.exception("Studio job failed")
            with self.lock:
                job.state, job.error, job.touched = (
                    "error",
                    "計算に失敗しました。Studioのログを確認してください。",
                    monotonic(),
                )

    def get(self, key, cancel=False):
        with self.lock:
            job = self.rows.get(key)
            if job is None:
                return None
            if cancel:
                job.stop.set()
                if job.state == "done":
                    job.state, job.stage, job.data = "cancelled", "中止しました", None
            job.touched = monotonic()
            return {
                "id": job.id,
                "state": job.state,
                "percent": job.percent,
                "stage": job.stage,
                "error": job.error,
            }, job.data

    def take(self, key):
        with self.lock:
            job = self.rows.get(key)
            if job is None or job.data is None:
                return None
            result, job.data = job.data, None
            return result


def handler(service, jobs):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, data, content_type, filename=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; form-action 'none'",
            )
            if filename:
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{filename}"'
                )
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def json(self, status, result):
            self.send(status, json_bytes(result), "application/json; charset=utf-8")

        def do_GET(self):
            path = urlsplit(self.path).path
            if path in STATIC:
                name, mime = STATIC[path]
                return self.send(
                    200, (WEB / name).read_bytes(), mime + "; charset=utf-8"
                )
            if path == "/favicon.ico":
                return self.send(204, b"", "image/x-icon")
            if path == "/api/info":
                return self.json(200, service.metadata())
            found = JOB_PATH.fullmatch(path)
            if found:
                job = jobs.get(found[1])
                if job and not found[2]:
                    return self.json(200, job[0])
                if job and found[2] and (data := jobs.take(found[1])) is not None:
                    return self.send(200, *data)
            self.json(404, {"error": "データがありません。"})

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in ("/api/jobs", "/api/load"):
                return self.json(404, {"error": "操作がありません。"})
            if self.headers.get_content_type() != "application/json":
                return self.json(415, {"error": "JSONを送信してください。"})
            # Same-origin JS submits JSON. Other sites cannot read the result or
            # bypass preflight; block cross-site fetches before parsing the body.
            if self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site"):
                return self.json(403, {"error": "別のオリジンからは操作できません。"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 8_000_000:
                    return self.json(413, {"error": "入力サイズの上限は8 MBです。"})
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise TypeError("入力はJSONオブジェクトで指定してください。")
                if path == "/api/load":
                    return self.json(200, service.load(data))
                if data.get("operation") == "hardware":
                    hosts = {f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")}
                    host = self.headers.get("Host")
                    origin = self.headers.get("Origin")
                    if (getattr(service, "hardware", None) is None or self.client_address[0] != "127.0.0.1"
                            or host not in hosts or (origin is not None and origin != f"http://{host}")):
                        return self.json(403, {"error": "実機検証はローカル起動時だけ使用できます。"})
                job = jobs.submit(data)
                if not job:
                    return self.json(
                        429,
                        {
                            "error": "生成キューが混雑しています。少し待って再試行してください。"
                        },
                    )
                return self.json(202, {"id": job.id})
            except (
                TypeError,
                ValueError,
                KeyError,
                OverflowError,
                RecursionError,
            ) as exc:
                self.json(400, {"error": str(exc)})

        def do_DELETE(self):
            found = JOB_PATH.fullmatch(urlsplit(self.path).path)
            if (
                found
                and not found[2]
                and self.headers.get("Sec-Fetch-Site")
                not in ("cross-site", "same-site")
            ):
                job = jobs.get(found[1], cancel=True)
                if job:
                    return self.json(200, job[0])
            self.json(404, {"error": "生成ジョブがありません。"})

    return Handler


def serve(service, host, port):
    if getattr(service, "hardware", None) is not None and host not in {"127.0.0.1", "localhost"}:
        raise ValueError("実機検証はループバックだけで起動できます。")
    jobs = Jobs(service)
    try:
        with ThreadingHTTPServer((host, port), handler(service, jobs)) as server:
            print(f"Plotter Studio · http://{host}:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    finally:
        jobs.close()
