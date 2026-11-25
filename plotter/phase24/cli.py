"""Phase 2.4 image OCR, writer profile learning and generation commands."""

from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from ..data import atomic_bytes, digest, download, read_json, write_json
from ..phase23.cli import FIXED_RUNS
from ..phase23.gallery import export
from .estimate import derive
from .experiment import Study, fit_and_evaluate, page_records
from .model import METHODS
from .ocr import OCR_REVISION, analyze
from .service import ImageStudio

OCR_ARCHIVE_SHA = "91d235c08f9ffa12e4874c0cf53332222b048fcddc36535da364102daa74d17b"


def add_phase24(commands):
    p = commands.add_parser("phase24", help="日本語手書き画像から筆跡を学習")
    p.add_argument("--config", type=Path, default=Path("phase24.toml"))
    p.add_argument("--out", type=Path)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("fetch-ocr")
    sub.add_parser("fetch-data")
    sub.add_parser("prepare")
    exp = sub.add_parser("experiment")
    exp.add_argument("--sdt", action="store_true")
    rec = sub.add_parser("recognize")
    rec.add_argument("image", type=Path)
    rec.add_argument("--transcript")
    rec.add_argument("--writer", default="local_writer")
    rec.add_argument("--name", default="upload")
    rec.add_argument("--source", default="local image")
    rec.add_argument("--license", default="provided by user")
    fit = sub.add_parser("learn")
    fit.add_argument("pages", nargs="+", type=Path)
    fit.add_argument("--name", default="local")
    gen = sub.add_parser("generate")
    gen.add_argument("text")
    gen.add_argument("--profile", type=Path)
    gen.add_argument("--method", choices=METHODS, default="geometry")
    gen.add_argument("--style", type=float, default=1.0)
    gen.add_argument("--shape", type=float, default=1.0)
    gen.add_argument("--placement", type=float, default=0.65)
    gen.add_argument("--variation", type=float, default=0.25)
    gen.add_argument("--neatness", type=float, default=1.0)
    gen.add_argument("--motion", action="store_true")
    gen.add_argument("--name", default="image-style")


def name_to_file(value):
    if Path(value).name != value or not value or value in {".", ".."}:
        raise ValueError("Provide a simple output name")
    return value


def fetch_ocr(study):
    root = study.detector.parent
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "ndlocr-lite.zip"
    if not archive.is_file():
        url = f"https://codeload.github.com/ndl-lab/ndlocr-lite/zip/{OCR_REVISION}"
        atomic_bytes(archive, download(url, OCR_ARCHIVE_SHA, 178 * 1024 * 1024))
    if digest(archive) != OCR_ARCHIVE_SHA:
        raise ValueError("Unexpected OCR package digest")
    with ZipFile(archive) as z:
        z.extractall(root)


def fetch_data(study):
    base = study.dataset["source"] + "/resolve/" + study.dataset["revision"]
    target = study.output / "sources"
    for name, sha in study.dataset["files"].items():
        name = name_to_file(name)
        file = target / name
        paths = "" if name == "README.md" else "images/"
        if not file.is_file():
            atomic_bytes(file, download(f"{base}/{paths}{name}", sha, 5 * 1024 * 1024))
        elif digest(file) != sha:
            raise ValueError(f"Unexpected source digest: {name}")


def dispatch_phase24(args):
    study = Study(args.config, args.out)
    if study.output.name == "runs" or any(
        p.parent.name == "runs" and p.name in FIXED_RUNS | {"phase2.3"}
        for p in (study.output, *study.output.parents)
    ):
        raise ValueError("Use a separate Phase 2.4 result directory")
    if args.action == "fetch-ocr":
        fetch_ocr(study)
    elif args.action == "fetch-data":
        fetch_data(study)
    elif args.action == "prepare":
        page_records(study)
    elif args.action == "experiment":
        fit_and_evaluate(study, with_sdt=args.sdt)
    elif args.action == "recognize":
        out = study.output / "uploads" / name_to_file(args.name)
        out.mkdir(parents=True, exist_ok=True)
        _, result = analyze(
            args.image,
            study.detector,
            transcript=args.transcript,
            corrected_path=out / "working.png",
        )
        raw = args.image.read_bytes()
        name = "original" + args.image.suffix.lower()
        atomic_bytes(out / name, raw)
        result["source"] = {
            "source": args.source,
            "writer_id": args.writer,
            "original": name,
            "image_sha256": digest(out / name),
            "license": args.license,
        }
        write_json(out / "ocr.json", result)
    elif args.action == "learn":
        ui = ImageStudio(study.studio, study.detector)
        all_rows = []
        analyses = []
        source = None
        for i, page in enumerate(args.pages):
            analysis = read_json(page / "ocr.json")
            if source and source["writer_id"] != analysis["source"]["writer_id"]:
                raise ValueError("Only combine pages by the same writer")
            source = analysis["source"]
            analyses.append(analysis)
            with Image.open(page / "working.png") as im:
                edits = page / "corrections.json"
                rows = derive(
                    im,
                    analysis,
                    ui.gen,
                    edits=read_json(edits) if edits.is_file() else None,
                )
            for row in rows:
                row["page"] = i
            write_json(page / "strokes.json", rows)
            all_rows.extend(r for r in rows if r["state"] == "accepted")
        profile = ui.model.train(all_rows, analyses, source, study.setup["seed"])
        profile["ocr_pages"] = [
            {
                k: m[k]
                for k in (
                    "raw_text",
                    "text",
                    "orientation",
                    "source",
                    "engine_revision",
                )
            }
            for m in analyses
        ]
        write_json(
            study.output / "profiles" / (name_to_file(args.name) + ".json"), profile
        )
    else:
        ui = ImageStudio(study.studio, study.detector)
        profile = read_json(args.profile) if args.profile else None
        payload = {
            k: getattr(args, k)
            for k in (
                "text",
                "method",
                "style",
                "shape",
                "placement",
                "variation",
                "neatness",
            )
        }
        result = ui.render(
            {**payload, "profile": profile},
            motion=("gesture", "a1") if args.motion else (),
        )
        output = study.output / "generated"
        name = name_to_file(args.name)
        export(output, name, result["document"])
        if args.motion:
            write_json(output / (name + "-motion.json"), result)
