"""Phase 2.5 document experiment and export commands."""

from pathlib import Path

from ..data import read_json, write_json
from ..phase23.gallery import export
from ..phase24.cli import name_to_file
from .service import Composer
from .study import DEFAULT, Study, train


def add_phase25(commands):
    parser = commands.add_parser("phase25", help="筆跡特徴の合成と文章配置")
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("train", help="手書き原画像と Phase 2.4 のモデルから学習")
    sub.add_parser("experiment", help="比較用の図と指標を再生成")
    generate = sub.add_parser("generate")
    generate.add_argument("text")
    generate.add_argument("--preset", default="combined")
    generate.add_argument("--recipe", type=Path)
    generate.add_argument("--direction", choices=("horizontal", "vertical"))
    generate.add_argument("--seed", type=int)
    generate.add_argument("--columns", type=int)
    generate.add_argument("--strength", type=float)
    generate.add_argument("--placement", type=float)
    generate.add_argument("--neatness", type=float)
    generate.add_argument("--variation", type=float)
    generate.add_argument("--name", default="composition")
    generate.add_argument("--motion", action="store_true")


def dispatch_phase25(args):
    from .experiment import compare, presets

    study = Study(args.config, args.out)
    if args.action == "train":
        train(study)
    elif args.action == "experiment":
        compare(study)
    else:
        composer = Composer(study.studio(), study.output, study.previous)
        preset = (
            read_json(args.recipe)
            if args.recipe
            else presets(composer.meta["writers"])[args.preset]
        )
        keys = (
            "direction",
            "seed",
            "columns",
            "strength",
            "placement",
            "neatness",
            "variation",
        )
        loaded = preset if preset.get("kind") == "plotter_25_recipe" else {}
        payload = {k: loaded[k] for k in keys if k in loaded}
        payload["seed"] = payload.get("seed", study.setup["seed"])
        payload.update(
            {k: getattr(args, k) for k in keys if getattr(args, k) is not None}
        )
        payload.setdefault(
            "columns", 16 if payload.get("direction") == "vertical" else 24
        )
        strength = 0.0 if args.preset == "classic" and not args.recipe else 1.0
        payload.setdefault("strength", strength)
        doc = composer.render(
            {**payload, "text": args.text, "recipe": preset.get("recipe", preset)}
        )
        name = name_to_file(args.name)
        export(study.output / "generated", name, doc)
        if args.motion:
            motion = composer.studio.motion(doc, composer.gen, ("gesture", "a1"))
            write_json(study.output / "generated" / f"{name}-motion.json", motion)
