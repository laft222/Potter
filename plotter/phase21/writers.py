"""Independent held-out evaluation on two person-derived font sources."""

import logging

from ..data import read_json, write_json
from ..phase2.benchmark import active, evaluate, summarize
from ..phase2.data import read_pack, write_pack
from ..phase2.model import adapt, diverse, train, variation_modes
from ..phase2.output import Generator
from ..stroke_evaluate import export_csv
from .experiment import export, sheet
from .model import Controls, VariationEngine

LOG = logging.getLogger(__name__)


def compare_writers(plan, output, seed):
    g = Generator(plan)
    store = g.features
    split = read_json(plan.output / "split.json")
    records = []
    sources = []
    views = []
    for source, target in (
        (plan.writers[0], plan.writers[1]),
        (plan.writers[1], plan.writers[0]),
    ):

        def load(name, subset):
            return read_pack(plan.output / "teachers" / name / f"{subset}.json.gz")

        source_train = load(source, "train")
        target_train = load(target, "train")
        target_test = load(target, "test")
        data = active(source_train, plan.confidence)
        support = diverse(active(target_train, plan.confidence), store, seed)
        held = [
            (c, r)
            for c, r in active(target_test, plan.confidence)
            if c in split["test"]
        ]
        if {c for c, _ in held} & {c for c, _ in data + support}:
            raise ValueError("Held-out writer benchmark overlaps support")
        method = "hierarchical"
        model = train(data, store, seed, (method, "stroke_rbf", "gnn"))
        model.update(
            kind="kanji-stroke-model",
            default=method,
            source=g.model["source"],
            writer=source_train["source"],
            variation=variation_modes(model, data, store, method),
        )
        model_path = output / "writers" / f"{source}-base.json.gz"
        write_pack(model_path, model)
        for n in (0, 12, 50):
            profile = adapt(model, support[:n], store, method) if n else None
            for style in ("faithful", "letter") if n == 50 else ("faithful",):
                records.extend(
                    evaluate(
                        held,
                        model,
                        store,
                        f"unseen_{target}",
                        n,
                        (method,),
                        adapter=profile,
                        style=style,
                    )
                )
            if n == 0:
                records.extend(
                    evaluate(
                        held,
                        model,
                        store,
                        f"unseen_{target}",
                        n,
                        ("reference", "stroke_rbf", "gnn"),
                    )
                )
            if n == 50:
                records.extend(
                    evaluate(
                        support[:n],
                        model,
                        store,
                        f"seen_{target}",
                        n,
                        (method,),
                        adapter=profile,
                    )
                )
                from ..data import digest

                profile_path = output / "writers" / f"{target}-50.json"
                write_json(
                    profile_path,
                    {
                        "method": method,
                        "writer": target_train["source"],
                        "adapter": profile,
                        "model_sha256": digest(model_path),
                    },
                )
                engine = VariationEngine(
                    Generator(plan, model_path, method, profile=profile_path),
                    Controls(variation=1.0, neatness=0.0),
                )
                _, images = export(
                    engine,
                    "永感謝様御議",
                    seed,
                    1,
                    18,
                    output / "writers" / target,
                    moving=False,
                )
                views.append((target, images[0]))
        sources.append(
            {
                "pretraining": source_train["source"],
                "heldout_font": target_train["source"],
                "fit_count": len(data),
                "test_count": len(held),
            }
        )
        LOG.info("Held-out comparison %s: %d test kanji", target, len(held))
    export_csv(output / "writers" / "characters.csv", records)
    export_csv(output / "writers" / "metrics.csv", summarize(records))
    write_json(
        output / "writers" / "sources.json",
        {"target_kind": "font_estimated", "data": sources},
    )
    sheet(
        output / "writer-comparison.png",
        views,
        "手書き由来の異なる書体へ適応",
        "2書体を入れ替え、各50字の見本で適応した同じ文字列。",
    )
