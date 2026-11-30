"""Serve Studio over a request-scoped stream on Vercel Functions."""

import asyncio
import base64
import json
import logging
from functools import lru_cache
from pathlib import Path
from threading import Event
from time import monotonic

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .server import OPERATIONS, STATIC, WEB, Cancelled
from .service import Service, json_bytes

LOG = logging.getLogger(__name__)
MAX_BODY = 4_000_000
JOB_SECONDS = 51
CHUNK = 96 * 1024
ROOT = Path(__file__).resolve().parents[2]
HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; "
    "style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; form-action 'none'",
}
BAD_INPUT = (TypeError, ValueError, KeyError, OverflowError, RecursionError)
TIME_MESSAGE = "制限時間内に完了しませんでした。文章や出力ページ数を減らしてください。"


class InputError(ValueError):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


async def read_input(request):
    if request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}:
        raise InputError("別のオリジンからは操作できません。", 403)
    if (
        request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        != "application/json"
    ):
        raise InputError("JSONを送信してください。", 415)
    data = bytearray()
    async for part in request.stream():
        if len(data) + len(part) > MAX_BODY:
            raise InputError("オンライン版の入力サイズ上限は4 MBです。", 413)
        data.extend(part)
    raw = json.loads(data)
    if not isinstance(raw, dict):
        raise InputError("入力はJSONオブジェクトで指定してください。", 400)
    return raw


def event_line(event, **fields):
    return json_bytes({"event": event, **fields}) + b"\n"


async def stream_job(get_service, payload, page, operation, slots):
    """Keep the result and cancellation token tied to this request."""
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    stopped = Event()
    deadline = monotonic() + JOB_SECONDS

    def check():
        if stopped.is_set():
            raise Cancelled()
        if monotonic() >= deadline:
            raise TimeoutError(TIME_MESSAGE)

    def update(percent, stage):
        check()
        loop.call_soon_threadsafe(queue.put_nowait, ("progress", percent, stage))

    def work():
        try:
            update(2, "入力を確認")
            result = get_service().run(payload, page, operation, update, check)
            check()
            if not isinstance(result, tuple):
                result = json_bytes(result), "application/json", None
            item = ("result", *result)
        except Cancelled:
            return
        except (*BAD_INPUT, TimeoutError) as exc:
            item = ("error", str(exc))
        except Exception:
            LOG.exception("Plotter Studio operation %s failed", operation)
            item = ("error", "計算に失敗しました。")
        if not stopped.is_set():
            loop.call_soon_threadsafe(queue.put_nowait, item)

    worker = None
    try:
        yield event_line("progress", percent=0, stage="実行を待機しています…")
        await asyncio.wait_for(slots.acquire(), max(0.01, deadline - monotonic()))
        worker = asyncio.create_task(asyncio.to_thread(work))
        try:
            while True:
                item = await asyncio.wait_for(
                    queue.get(), max(0.01, deadline - monotonic())
                )
                kind, *fields = item
                if kind == "progress":
                    yield event_line("progress", percent=fields[0], stage=fields[1])
                elif kind == "error":
                    yield event_line("error", message=fields[0])
                    break
                else:
                    data, mime, filename = fields
                    yield event_line("file", mime=mime, filename=filename)
                    for i in range(0, len(data), CHUNK):
                        part = base64.b64encode(data[i : i + CHUNK]).decode("ascii")
                        yield event_line("chunk", data=part)
                    yield event_line("done")
                    break
        finally:
            # Keep the CPU slot until the worker actually exits, including on
            # a client disconnect while numerical work is still in progress.
            worker.add_done_callback(lambda _: slots.release())
    except TimeoutError:
        yield event_line("error", message=TIME_MESSAGE)
    finally:
        stopped.set()


def create_app(root=ROOT):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    slots = asyncio.Semaphore(2)

    @lru_cache(maxsize=1)
    def service():
        return Service(root / "phase50.toml")

    @app.exception_handler(InputError)
    async def bad_input(_request, exc):
        return JSONResponse(
            {"error": str(exc)}, status_code=exc.status, headers=HEADERS
        )

    @app.get("/api/info")
    def info():
        return JSONResponse(
            service().metadata() | {"execution": "stream"}, headers=HEADERS
        )

    @app.post("/api/load")
    async def load(request: Request):
        try:
            payload = await read_input(request)
            loaded = await asyncio.to_thread(service().load, payload)
        except InputError:
            raise
        except BAD_INPUT as exc:
            raise InputError(str(exc), 400) from exc
        return JSONResponse(loaded, headers=HEADERS)

    @app.post("/api/run")
    async def run(request: Request):
        try:
            raw = await read_input(request)
            operation, page = raw.get("operation"), raw.get("page", 0)
            if (
                not isinstance(operation, str)
                or operation not in OPERATIONS
                or type(page) is not int
                or not 0 <= page < 200
            ):
                raise ValueError("出力形式かページ番号が不正です。")
        except InputError:
            raise
        except BAD_INPUT as exc:
            raise InputError(str(exc), 400) from exc
        return StreamingResponse(
            stream_job(service, raw.get("project"), page, operation, slots),
            media_type="application/x-ndjson",
            headers=HEADERS,
        )

    @app.get("/{path:path}")
    def static(path: str):
        route = "/" + path
        if route == "/favicon.ico":
            return Response(status_code=204, headers=HEADERS)
        if route not in STATIC:
            return JSONResponse(
                {"error": "ページがありません。"}, status_code=404, headers=HEADERS
            )
        name, mime = STATIC[route]
        return Response(
            (WEB / name).read_bytes(),
            media_type=mime + "; charset=utf-8",
            headers=HEADERS,
        )

    return app
