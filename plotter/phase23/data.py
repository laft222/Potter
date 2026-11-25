"""Fixed, shared support/query partitions from saved Phase 1.2–2 teachers."""

from pathlib import Path

import numpy as np

from ..data import digest, read_json
from ..phase2.data import read_pack
from ..phase12.benchmark import group_for
from ..phase12.curves import warp_glyph
from ..phase22.service import Studio

WRITERS = ("klee", "tegomin", "tekitou")
LABELS = {"klee": "Klee One", "tegomin": "New Tegomin", "tekitou": "適当ポエム"}
BASES = {"tegomin": "tekitou", "tekitou": "tegomin"}
SCRIPTS = ("kanji", "hiragana", "katakana")
BUDGETS = (12, 50, 100)
QUERY = "感謝様森議海礼申上おしますようげアイウカナミ"
LETTER = "感謝します。\nお礼を申し上げます。"
# Extra example characters have no influence on the benchmark selection or averages.
DEMOS = tuple(dict.fromkeys(c for c in LETTER if c not in QUERY + "\n。"))


def script(c):
    return (
        "hiragana"
        if "ぁ" <= c <= "ゖ"
        else "katakana"
        if "ァ" <= c <= "ヺ"
        else "kanji"
    )


class StudyData:
    def __init__(self, settings, seed, *, include_targets=False):
        self.settings = Path(settings).resolve()
        self.root = self.settings.parent / "runs"
        studio = Studio(self.settings, self.root / "phase2.3")
        self.gen = studio.generator("klee")
        self.store = self.gen.features
        self.glyphs = self.gen.glyphs
        self.source = self.gen.model["source"]
        self.writers = {}
        reserved = set(QUERY) | set(DEMOS)
        reserved_families = {group_for(c) for c in reserved if script(c) != "kanji"}
        for name in WRITERS:
            train_path = self.root / f"phase2/teachers/{name}/train.json.gz"
            test_path = self.root / f"phase2/teachers/{name}/test.json.gz"
            phase = "phase1.3" if name == "klee" else "phase1.2"
            kana_path = self.root / f"{phase}/teachers/{name}.json"
            train, kana = read_pack(train_path), read_json(kana_path)
            kana = kana.get("samples", kana.get("records"))
            candidates = {c: r for c, r in train["rows"].items() if c not in reserved}
            candidates.update(
                {
                    r["character"]: r
                    for r in kana
                    if script(r["character"]) != "kanji"
                    and group_for(r["character"]) not in reserved_families
                }
            )
            groups = {
                s: [
                    c
                    for c in sorted(candidates)
                    if script(c) == s and candidates[c]["confidence"] >= 0.48
                ]
                for s in SCRIPTS
            }
            random = np.random.default_rng(seed)
            for group in groups.values():
                random.shuffle(group)
            # 50% kanji, 25% each kana script, identical nested budgets for every method.
            support = []
            for k in range(25):
                support.extend(
                    (
                        groups["kanji"][2 * k],
                        groups["kanji"][2 * k + 1],
                        groups["hiragana"][k],
                        groups["katakana"][k],
                    )
                )
            references = {}
            if include_targets:
                references = {
                    **read_pack(test_path)["rows"],
                    **{r["character"]: r for r in kana},
                }
                if any(
                    c not in references or references[c]["confidence"] < 0.48
                    for c in QUERY
                ):
                    raise ValueError(f"Missing shared test references for {name}")
            self.writers[name] = {
                "support": support,
                "seen": [support[0], support[2], support[3]],
                "target": references,
                "train": candidates,
                "provenance": train["source"],
                "paths": {
                    p.name: digest(p) for p in (train_path, test_path, kana_path)
                },
            }

    def curves(self, char, row):
        if "curves" in row:
            return [np.asarray(c) for c in row["curves"]]
        return warp_glyph(self.glyphs[char], row["global"], row["local"])

    def figures(self, writer, budget):
        group = self.writers[writer]
        return [(c, group["train"][c]) for c in group["support"][:budget]]
