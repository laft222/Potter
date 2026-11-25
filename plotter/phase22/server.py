"""Loopback-only HTTP server for the stroke studio."""

import json
import os
import re
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .render import pure_svg
from .service import Studio

WEB = Path(__file__).with_name("web")
STATIC = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/phase26.js": ("phase26.js", "text/javascript"),
    "/phase27.js": ("phase27.js", "text/javascript"),
    "/phase28.js": ("phase28.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}
OUTPUT_FILES = {
    "research.png": "image/png",
    "research.svg": "image/svg+xml",
    "figure-data.json": "application/json",
    "render-audit.json": "application/json",
    "pure-letter.png": "image/png",
    "pure-letter.svg": "image/svg+xml",
}


def build_parser(commands):
    p = commands.add_parser("phase22", help="ローカルのストローク検証デモ")
    p.add_argument("--settings", type=Path, default=Path("phase21.toml"))
    p.add_argument("--out", type=Path, default=Path("runs/phase2.2"))
    sub = p.add_subparsers(dest="action", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--port", type=int, default=8765)
    sub.add_parser("figures")


def dispatch(args):
    studio = Studio(args.settings, args.out)
    if args.action == "figures":
        from .research import build

        build(studio.plan.output.parent, studio.result)
    else:
        if not 0 <= args.port <= 65535:
            raise ValueError("ポート番号が不正です")
        serve(studio, args.port)


def handler(studio):
    root24 = studio.previous.parent / "phase2.4"
    root25 = studio.previous.parent / "phase2.5"
    root26 = studio.previous.parent / "phase2.6"
    root27 = studio.previous.parent / "phase2.7"
    root28 = studio.previous.parent / "phase2.8"
    root29 = studio.previous.parent / "phase2.9"

    @lru_cache(maxsize=1)
    def component_style():
        from ..phase29.corpus import Study
        from ..phase29.inference import Documents

        return Documents(Study(root29.parent.parent / "phase29.toml", root29))

    @lru_cache(maxsize=1)
    def kanji_hierarchy():
        from ..phase28.corpus import Study
        from ..phase28.service import Documents

        return Documents(Study(root28.parent.parent / "phase28.toml", root28))

    @lru_cache(maxsize=1)
    def stroke_study():
        from ..phase27.corpus import Study
        from ..phase27.service import Workshop

        return Workshop(Study(root27.parent.parent/"phase27.toml",root27))

    @lru_cache(maxsize=1)
    def exhibit():
        from ..phase26.service import Exhibition

        return Exhibition(studio, root26, root25, root24)

    @lru_cache(maxsize=1)
    def composition_studio():
        from ..phase25.service import Composer

        return Composer(studio, root25, root24)

    @lru_cache(maxsize=1)
    def image_studio():
        from ..phase24.ocr import OCR_REVISION
        from ..phase24.service import ImageStudio

        detector = root24 / "dependencies" / f"ndlocr-lite-{OCR_REVISION}"
        return ImageStudio(
            studio, Path(os.environ.get("PLOTTER_NDLOCR_HOME", detector))
        )

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, data, kind):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def reply(self, data, code=200):
            self.respond(
                code,
                json.dumps(data, ensure_ascii=False, allow_nan=False).encode(),
                "application/json; charset=utf-8",
            )

        def do_GET(self):
            parsed = urlsplit(self.path)
            try:
                if parsed.path in STATIC:
                    file, kind = STATIC[parsed.path]
                    return self.respond(
                        200, (WEB / file).read_bytes(), kind + "; charset=utf-8"
                    )
                if parsed.path == "/api/info":
                    manifest = {**studio.manifest(), "imageLearning": True}
                    if (root25 / "profiles/index.json").is_file():
                        manifest["compositionStudio"] = True
                    if (root26 / "model.json").is_file():
                        manifest["qualityExhibit"] = True
                    if (root27 / "model.json").is_file():
                        manifest["strokeStudy"] = True
                    if (root28 / "model.json.gz").is_file():
                        manifest["kanjiHierarchy"] = True
                    if (root29 / "model.json.gz").is_file():
                        manifest["componentStyle"] = True
                    return self.reply(manifest)
                if parsed.path == "/phase29/library":
                    from ..phase29 import METHODS, POLICIES

                    inst = component_style()
                    return self.reply({
                        "methods": METHODS, "policies": POLICIES,
                        "letter": inst.study.spec["letter"], "complex": inst.study.spec["complex"],
                        "writers": sorted(inst.library.writer_pose),
                    })
                if parsed.path in {"/phase29/metrics.png", "/phase29/families.png"}:
                    path = root29 / "examples" / Path(parsed.path).name
                    return self.respond(200, path.read_bytes(), "image/png")
                if parsed.path == "/phase28/library":
                    from ..phase28 import METHODS

                    inst = kanji_hierarchy()
                    return self.reply({"methods": METHODS, "examples": inst.study.spec["examples"],
                                       "letter": inst.study.spec["letter"], "complex": inst.study.spec["complex"],
                                       "writers": sorted(inst.library.writer_pose)})
                if parsed.path in {"/phase28/placement.png","/phase28/heldout-comparison.png"}:
                    path = root28 / "examples" / Path(parsed.path).name
                    return self.respond(200, path.read_bytes(), "image/png")
                if parsed.path == "/phase27/library":
                    from ..phase27.service import METHODS

                    inst = stroke_study()
                    return self.reply({"methods":METHODS,"seed":inst.model["seed"],
                                       "model_sha256":inst.sha,"text":inst.study.prompt,
                                       "letter":inst.study.spec["letter"],
                                       "source_label":"IngCrowd / CC BY-NC 4.0"})
                if parsed.path in {"/phase27/original.png","/phase27/comparison.png"}:
                    return self.respond(200,(root27/"stages"/Path(parsed.path).name).read_bytes(),"image/png")
                if parsed.path == "/phase26/library":
                    from ..phase25.service import GROUPS

                    inst = exhibit()
                    ids = inst.composer.meta["writers"]
                    return self.reply({
                        "presets": inst.presets(),
                        "writers": {w: inst.composer.profile(w)["source"] for w in ids},
                        "groups": list(GROUPS),
                        "model_sha256": inst.sha,
                        "seed": inst.model["seed"],
                    })
                source26 = re.fullmatch(r"/phase26/source/(handwriting_\d{3})", parsed.path)
                if source26:
                    writer = source26.group(1)
                    inst = exhibit()
                    if writer not in inst.composer.meta["writers"]:
                        return self.reply({"error":"筆記者が見つかりません"},404)
                    folder = root26 if writer in inst.model["profiles"] else root24
                    return self.respond(200,(folder/"sources"/f"{writer}.jpg").read_bytes(),"image/jpeg")
                if parsed.path == "/phase25/library":
                    from ..data import read_json
                    from ..phase25.experiment import presets

                    library = read_json(root25 / "profiles/index.json")
                    return self.reply({**library, "presets": presets(library["writers"])})
                source25 = re.fullmatch(r"/phase25/source/(handwriting_\d{3})", parsed.path)
                if source25:
                    from ..data import read_json

                    writer = source25.group(1)
                    library = read_json(root25 / "profiles/index.json")
                    if writer not in library["writers"]:
                        return self.reply({"error": "筆記者が見つかりません"}, 404)
                    jpg = root24 / "sources" / f"{writer}.jpg"
                    return self.respond(200, jpg.read_bytes(), "image/jpeg")
                if parsed.path == "/phase24/presets":
                    from ..data import read_json

                    config = read_json(root24 / "report.json")["settings"]
                    budget = max(config["budgets"])
                    return self.reply(
                        {
                            "presets": [
                                f"handwriting_{i:03d}-{budget}"
                                for i in config["presets"]
                            ],
                            "text": config["demo_text"],
                        }
                    )
                match = re.fullmatch(
                    r"/phase24/(preset|source)/(handwriting_\d{3})-(\d{1,3})",
                    parsed.path,
                )
                if match:
                    from ..data import read_json

                    kind, name, budget = match.groups()
                    profile = read_json(root24 / "profiles" / f"{name}-{budget}.json")
                    if kind == "source":
                        jpg = root24 / "sources" / f"{name}.jpg"
                        return self.respond(200, jpg.read_bytes(), "image/jpeg")
                    page = root24 / "pages" / name
                    return self.reply(
                        {
                            "profile": profile,
                            "analysis": read_json(page / "ocr.json"),
                            "rows": read_json(page / "strokes.json"),
                        }
                    )
                if parsed.path == "/api/few":
                    return self.reply(studio.few_information())
                if parsed.path == "/api/reference":
                    return self.reply(
                        studio.evaluation_reference(
                            parse_qs(parsed.query).get("char", [""])[0]
                        )
                    )
                if parsed.path in {
                    "/phase23/comparison.json",
                    "/phase23/repetition.json",
                }:
                    file = studio.previous.parent / "phase2.3" / Path(parsed.path).name
                    return self.respond(
                        200, file.read_bytes(), "application/json; charset=utf-8"
                    )
                if parsed.path.startswith("/figures/"):
                    name = parsed.path.removeprefix("/figures/")
                    if name in OUTPUT_FILES:
                        return self.respond(
                            200, (studio.result / name).read_bytes(), OUTPUT_FILES[name]
                        )
                return self.reply({"error": "ページがありません"}, 404)
            except FileNotFoundError:
                self.reply(
                    {"error": "成果物がありません。先に figures を実行してください。"},
                    404,
                )
            except (TypeError, ValueError, KeyError) as e:
                self.reply({"error": str(e)}, 400)

        def do_POST(self):
            # Default binds loopback. JSON-only and no CORS headers prevent cross-site form requests.
            try:
                if self.headers.get_content_type() != "application/json":
                    return self.reply({"error": "JSONを送ってください"}, 415)
                count = int(self.headers.get("Content-Length", 0))
                size_limit = (
                    14_000_000 if self.path.startswith("/api/phase24/") else 32768
                )
                if not 0 < count <= size_limit:
                    return self.reply({"error": "入力サイズが不正です"}, 413)
                payload = json.loads(self.rfile.read(count))
                if not isinstance(payload, dict):
                    raise ValueError("入力が不正です")
                if self.path == "/api/phase29/inspect":
                    settings = {k:payload.get(k) for k in ("anchor", "policy")}
                    return self.reply(component_style().inspect(
                        payload.get("character"), payload.get("method","e"), payload.get("writer"), settings))
                if self.path == "/api/phase29/generate":
                    return self.reply({"document":component_style().render(payload)})
                if self.path == "/api/phase29/source":
                    return self.reply(component_style().sample(payload.get("sample")))
                if self.path == "/api/phase28/inspect":
                    return self.reply(kanji_hierarchy().inspect(
                        payload.get("character"),payload.get("method","d"),payload.get("writer")))
                if self.path == "/api/phase28/generate":
                    return self.reply({"document":kanji_hierarchy().render(payload)})
                if self.path == "/api/phase28/source":
                    result=kanji_hierarchy().sample(payload.get("sample"))
                    return self.reply(result)
                if self.path == "/api/phase27/compare":
                    inst = stroke_study()
                    left = payload.pop("left","a")
                    right = payload.pop("right","d")
                    if payload.get("scope","seen") not in {"seen","strict"}:
                        raise ValueError("公開原稿の評価プロトコルはCLIで実行してください")
                    return self.reply({"left":inst.render({**payload,"method":left}),
                                       "right":inst.render({**payload,"method":right}),
                                       "model_sha256":inst.sha})
                if self.path in {"/api/phase26/generate","/api/phase26/compare","/api/phase26/motion"}:
                    inst = exhibit()
                    preset = payload.pop("preset","letter")
                    if not isinstance(preset,str):
                        raise ValueError("筆跡プリセットを指定してください")
                    mode = payload.pop("method","refined")
                    if self.path.endswith("/compare"):
                        pre, ta = inst.render(payload,"legacy",preset,details=True)
                        new, tb = inst.render(payload,"refined",preset,details=True)
                        return self.reply({"legacy":pre,"refined":new,"seconds":[ta,tb]})
                    doc, seconds = inst.render(payload,mode,preset,details=True)
                    result={"document":doc,"seconds":seconds}
                    if self.path.endswith("/motion"):
                        if len(doc["glyphs"])>75:
                            raise ValueError("運筆シミュレーションは75字までです")
                        result["motion"]=studio.motion(doc,inst.gen,("gesture","a1"))
                    return self.reply(result)
                if self.path == "/api/phase25/compose":
                    return self.reply({"document": composition_studio().render(payload)})
                if self.path.startswith("/api/phase24/"):
                    if self.path == "/api/phase24/recognize":
                        return self.reply(image_studio().read(payload))
                    if self.path == "/api/phase24/learn":
                        return self.reply(image_studio().learn(payload))
                    if self.path == "/api/phase24/generate":
                        return self.reply(image_studio().render(payload))
                if self.path == "/api/hierarchy":
                    return self.reply(studio.hierarchy(payload))
                if self.path in ("/api/generate", "/api/motion", "/api/svg"):
                    result = studio.generate(
                        payload, ("gesture", "a1") if self.path == "/api/motion" else ()
                    )
                    if self.path == "/api/svg":
                        return self.respond(
                            200, pure_svg(result["document"]), "image/svg+xml"
                        )
                    return self.reply(result)
                self.reply({"error": "ページがありません"}, 404)
            except (TypeError, ValueError, KeyError) as e:
                self.reply({"error": str(e)}, 400)
            except Exception as e:
                self.log_error("%r", e)
                self.reply(
                    {
                        "error": "生成処理に失敗しました。サーバーログを確認してください。"
                    },
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )

    return Handler


def serve(studio, port):
    with ThreadingHTTPServer(("127.0.0.1", port), handler(studio)) as server:
        print(f"Phase 2.2 · http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
