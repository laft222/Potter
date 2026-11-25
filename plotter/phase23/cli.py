"""Reproduce the Phase 2.3 study or run a selected backend on a new passage."""

from argparse import ArgumentTypeError
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from ..data import atomic_bytes, digest, download, write_json
from ..phase2.data import read_pack
from .data import BUDGETS, LABELS, WRITERS

DEFAULT_OUTPUT = Path("runs/phase2.3")
FIXED_RUNS = {
    "ballpoint",
    "smoke",
    "phase1",
    "phase1.1",
    "phase1.2",
    "phase1.3",
    "phase1.4",
    "phase2",
    "phase2.1",
    "phase2.2",
}
DRIVE_ID = "1KtPluui38nEiPbnF3x9kIZFW_h11zXVz"
SOURCE_SHA = "b6c95457191ee9b1d6b77cffbc05601f47ab5cfc3e0d7d5a85ace7e38bf74cb8"


def positive(value):
    value = int(value)
    if value < 1:
        raise ArgumentTypeError("must be a positive integer")
    return value


def add_phase23(commands):
    from .benchmark import ALL_METHODS
    from .sdt import FONT

    parser = commands.add_parser("phase23", help="既存モデルとの比較と日本語SDTの実行")
    parser.add_argument("--settings", type=Path, default=Path("phase21.toml"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=22326)
    parser.add_argument("--sdt-source", type=Path)
    parser.add_argument("--sdt-weights", type=Path)
    parser.add_argument("--font", type=Path, default=Path(FONT))
    parser.add_argument("--threads", type=positive, default=2)
    action = parser.add_subparsers(dest="action", required=True)
    action.add_parser("fetch-sdt")
    action.add_parser("fit")
    infer = action.add_parser("infer")
    infer.add_argument("--batch", type=positive, default=8)
    action.add_parser("ablation")
    action.add_parser("evaluate")
    gen = action.add_parser("generate")
    gen.add_argument("text")
    gen.add_argument("--writer", choices=WRITERS, default="klee")
    gen.add_argument("--budget", choices=BUDGETS, type=int, default=50)
    gen.add_argument("--method", choices=ALL_METHODS, default="sdt")
    gen.add_argument("--motion", action="store_true")


def fetch_sdt(cache):
    from .sdt import CHECKPOINT_SHA, COMMIT

    archives = [
        (
            cache / "source.zip",
            f"https://codeload.github.com/dailenson/SDT/zip/{COMMIT}",
            SOURCE_SHA,
            8 * 1024**2,
        ),
        (
            cache / "japanese.pth",
            f"https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t&uuid=phase23-research",
            CHECKPOINT_SHA,
            275 * 1024**2,
        ),
    ]
    for file, url, sha, size in archives:
        if not file.is_file():
            atomic_bytes(file, download(url, sha, size))
        elif digest(file) != sha:
            raise ValueError(f"Unexpected checksum: {file}")
    # The zip digest pins the upstream contents before extraction.
    with ZipFile(cache / "source.zip") as archive:
        archive.extractall(cache)
        atomic_bytes(cache / "SDT-LICENSE.txt", archive.read(f"SDT-{COMMIT}/LICENSE"))


def generate(args, source, weights):
    from ..phase22.service import Studio
    from .data import QUERY, StudyData
    from .gallery import document, export
    from .geometry import blend, decode
    from .native import native_prediction
    from .sdt import CHECKPOINT_SHA, SDT, condition_image

    data = StudyData(args.settings, args.seed)
    examples = data.figures(args.writer, args.budget)
    text = data.gen.normalize(args.text)
    chars = list(dict.fromkeys(c for c in text if not c.isspace() and c != "。"))
    if not chars or len(text) > 80:
        raise ValueError("Use up to 80 characters with one or more kana or kanji")
    file = args.out / "models" / f"{args.writer}-{args.budget}.json.gz"
    model = read_pack(file) if args.method not in {"reference", "sdt"} else None
    support = [c for c, _ in examples]
    if model and model["support"] != support:
        raise ValueError("Native model and requested conditioning samples differ")
    raw = None
    if args.method in {"sdt", "hybrid"}:
        runner = SDT(source, weights, args.threads)
        images = [condition_image(data.curves(c, r)) for c, r in examples]
        start = perf_counter()
        raw = []
        for i in range(0, len(chars), 8):
            raw.extend(runner.generate(images, chars[i : i + 8], args.font))
        write_json(
            args.out / "generation" / f"{args.method}-raw.json",
            {
                "glyphs": dict(zip(chars, raw, strict=True)),
                "support": support,
                "checkpoint_sha256": CHECKPOINT_SHA,
                "seconds": perf_counter() - start,
            },
        )
    fields = {}
    for i, c in enumerate(chars):
        ref = [s.cubics for s in data.glyphs[c].strokes]
        if args.method == "reference":
            curves = ref
        elif args.method in {"sdt", "hybrid"}:
            curves, _ = decode(raw[i], ref)
            if args.method == "hybrid":
                baseline, params = native_prediction(data, model, c, "hierarchical")
                curves, _ = blend(data.glyphs[c], baseline, params, curves)
        else:
            curves, _ = native_prediction(data, model, c, args.method)
        fields[c] = {
            "status": "seen"
            if c in support
            else "unseen"
            if c in QUERY
            else "outside_study",
            "curves": {args.method: curves},
        }
    case = {
        "writer": LABELS[args.writer],
        "budget": args.budget,
        "support": support,
        "glyphs": fields,
        "plotter_checkpoint_sha256": digest(file)
        if model
        else data.source["archive_sha256"],
        "sdt_checkpoint_sha256": CHECKPOINT_SHA,
    }
    result = document(data, case, text, args.method, seed=args.seed)
    output = args.out / "generation"
    export(output, args.method, result)
    if args.motion:
        motion = Studio(args.settings, args.out).motion(
            result, data.gen, ("gesture", "a1")
        )
        write_json(
            output / f"{args.method}-motion.json",
            {"document": result, "motion": motion},
        )


def dispatch_phase23(args):
    from .benchmark import evaluate
    from .gallery import gallery
    from .infer import infer
    from .native import baseline
    from .sdt import COMMIT

    args.out = args.out.resolve()
    if args.out.name == "runs" or any(
        p.parent.name == "runs" and p.name in FIXED_RUNS
        for p in (args.out, *args.out.parents)
    ):
        raise ValueError("Phase 2.3 needs an independent results directory")
    cache = args.out / "inputs" / "sdt"
    source = args.sdt_source or cache / f"SDT-{COMMIT}"
    weights = args.sdt_weights or cache / "japanese.pth"
    if args.action == "fetch-sdt":
        fetch_sdt(cache)
    elif args.action == "fit":
        baseline(args.settings, args.out, args.seed)
    elif args.action == "infer":
        infer(
            args.settings,
            args.out,
            source,
            weights,
            args.seed,
            batch=args.batch,
            threads=args.threads,
            font=args.font,
        )
    elif args.action == "evaluate":
        dataset, shelf, raw = evaluate(args.settings, args.out, args.seed)
        gallery(args.settings, args.out, dataset, shelf, raw, args.seed)
    elif args.action == "ablation":
        from .ablation import compare_input

        compare_input(
            args.settings, args.out, source, weights, args.seed, args.font, args.threads
        )
    else:
        generate(args, source, weights)
