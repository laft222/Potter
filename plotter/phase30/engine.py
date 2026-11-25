"""Reuse Phase 2.9 inference with explicit canonical and support conditions."""

from copy import copy
from functools import lru_cache
from types import SimpleNamespace

from ..phase2.data import read_pack
from ..phase24.model import StyleEngine
from ..phase29 import layout
from ..phase29.inference import Documents, load_model

TRIALS = {
    "hierarchical": ("a", {}),
    "legacy_parts": ("b", {}),
    "writer_shape": ("c", {}),
    "relative_layout": ("d", {}),
    "unanchored_parts": ("e", {}),
    "pre_repair": ("f", {"trace": True}),
    "repaired": ("f", {"trace": True}),
    "single_example_pre": ("f", {"trace": True, "policy": "example"}),
    "single_example": ("f", {"trace": True, "policy": "example"}),
    "isotropic_pre": ("f", {"trace": True, "preserve_aspect": True}),
    "isotropic": ("f", {"trace": True, "preserve_aspect": True}),
}


class Analysis(Documents):
    def __init__(self, study):
        model = load_model(study.previous)
        if study.spec["canonical"] == "legacy":
            gen = study.legacy.generator()
            if gen.model_hash != model["legacy_sha256"]:
                raise ValueError(
                    "Exact replay requires the original Phase 2.9 legacy checkpoint"
                )
        else:
            gen = study.catalog
            styler = StyleEngine(gen)
            population = read_pack(study.previous / "fit.json.gz")
            model["baseline"] = styler.train(
                population,
                [],
                {"writer_id": "phase30_pool"},
                study.spec["seed"],
                include_native=False,
            )
            model["writer_controls"] = {}
        self.configure(SimpleNamespace(out=study.previous), gen, model)
        self.diagnostic = study

    def with_support(self, records):
        """Keep the population frozen and refit only personal effects from selected rows."""
        result = copy(self)
        writers = {r["writer"] for r in records}
        ids = {r["sample"] for r in records}
        result.support = records
        result.records = result.population + records
        result.support_items = [r for r in self.support_items if r["sample"] in ids]
        result.model = {**self.model}
        support_writers = {r["writer"] for r in self.support}
        fitted = {
            w: p
            for w, p in self.model["writer_controls"].items()
            if w not in support_writers
        }
        for writer in sorted(writers):
            own = [r for r in records if r["writer"] == writer]
            saved = self.model["writer_controls"].get(writer)
            if saved and len(own) == sum(r["writer"] == writer for r in self.support):
                fitted[writer] = saved
            elif len(own) >= 3:
                fitted[writer] = self.styler.train(
                    own,
                    [],
                    {"writer_id": writer},
                    self.diagnostic.spec["seed"],
                    include_native=False,
                )
        result.model["writer_controls"] = fitted
        pooled = self.model["writer_pose"]
        residual = layout.preferences(self.model["population"], result.support_items)
        result.model["writer_pose"] = {
            "all": {k: v for k, v in pooled["all"].items() if k not in support_writers}
            | residual["all"],
            "parts": {
                k: v
                for k, v in pooled["parts"].items()
                if k.split("|", 1)[0] not in support_writers
            }
            | residual["parts"],
        }
        result.controls = lru_cache(maxsize=6)(Documents.controls.__get__(result))
        result.bank = lru_cache(maxsize=6)(Documents.bank.__get__(result))
        result.glyph = lru_cache(maxsize=3072)(Documents.glyph.__get__(result))
        return result

    def trial(self, char, stage, writer):
        method, kwargs = TRIALS[stage]
        paths, note = self.glyph(char, method, writer, **kwargs)
        return (
            note["pre_repair"]
            if stage in {"pre_repair", "single_example_pre", "isotropic_pre"}
            else paths
        ), note
