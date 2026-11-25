"""Character N-gram and masked Japanese BERT over OCR-supplied candidates."""

from collections import Counter
from math import log
from pathlib import Path
from urllib.request import urlopen

from ..data import digest, read_json, write_json

BERT_MODEL = "cl-tohoku/bert-base-japanese-char-v3"
BERT_REVISION = "ccddee593a9e03a589ae1feedcd4d1eb06d6ba02"
BERT_HASHES = {
    "README.md": "0f1a671d6f9c7836af8576c3a262c33f0de55e4fc8b9a990c6b6083a8c82f0ea",
    "config.json": "555245f0e3c4fc2362fc39026d665f605be28aa03a47b2ea99d6f5aeb9bebabf",
    "pytorch_model.bin": "eb91b018b5226bdede70a07333ad58507a0479ffd3f2698109c29110e9078ee0",
    "vocab.txt": "57411bcac5e9559f2aa4d316a2217289048cb40fe23187b02a81aeb3e5d61cf3",
}


def fetch_bert(out):
    root = out / "assets/japanese-bert"
    root.mkdir(parents=True, exist_ok=True)
    for name, checksum in BERT_HASHES.items():
        path = root / name
        if not path.exists():
            from tempfile import NamedTemporaryFile

            url = f"https://huggingface.co/{BERT_MODEL}/resolve/{BERT_REVISION}/{name}"
            with (
                NamedTemporaryFile(dir=root) as temporary,
                urlopen(url, timeout=80) as response,
            ):
                total = 0
                while block := response.read(1024**2):
                    total += len(block)
                    if total > 450 * 1024**2:
                        raise ValueError("Unexpected large BERT asset")
                    temporary.write(block)
                temporary.flush()
                if digest(Path(temporary.name)) != checksum:
                    raise ValueError(f"BERT checksum mismatch: {name}")
                # Atomic copy into the final cache path, while the source is still open.
                from shutil import copyfile

                pending = Path(temporary.name + ".download")
                try:
                    copyfile(temporary.name, pending)
                    pending.replace(path)
                finally:
                    pending.unlink(missing_ok=True)
        if digest(path) != checksum:
            raise ValueError(f"BERT checksum mismatch: {name}")
    return root


class NGram:
    def __init__(self, lines):
        self.char = Counter("".join(lines))
        self.context = Counter()
        self.pairs = Counter()
        for line in lines:
            padded = "^^" + line + "$$"
            for i, c in enumerate(line, 2):
                for frame in (
                    (padded[i - 1], padded[i + 1]),
                    (padded[i - 2 : i], ""),
                    ("", padded[i + 1 : i + 3]),
                ):
                    self.context[frame] += 1
                    self.pairs[frame, c] += 1
        self.total = sum(self.char.values())

    def scores(self, text, i, candidates):
        frames = (
            (text[i - 1 : i] or "^", text[i + 1 : i + 2] or "$"),
            (("^^" + text)[i : i + 2], ""),
            ("", (text + "$$")[i + 1 : i + 3]),
        )
        result = {}
        for c in candidates:
            prior = (self.char[c] + 0.12) / (self.total + 0.12 * (len(self.char) + 300))
            score = sum(
                (self.pairs[frame, c] + 5 * prior) / (self.context[frame] + 5)
                for frame in frames
            ) / len(frames)
            result[c] = log(score)
        return result


class Bert:
    def __init__(self, root):
        import torch
        from transformers import BertForMaskedLM

        self.torch = torch
        torch.set_num_threads(1)
        self.model = BertForMaskedLM.from_pretrained(
            root, local_files_only=True, weights_only=True
        ).eval()
        self.vocab = {
            tok: i
            for i, tok in enumerate((root / "vocab.txt").read_text().splitlines())
        }

    def compute(self, text, sets):
        torch = self.torch
        ids = [
            self.vocab["[CLS]"],
            *[self.vocab.get(c, self.vocab["[UNK]"]) for c in text],
            self.vocab["[SEP]"],
        ]
        result = [{} for _ in text]
        indices = [i for i in range(len(text)) if len(sets[i]) > 1]
        for begin in range(0, len(indices), 12):
            chunk = indices[begin : begin + 12]
            tensor = torch.tensor([ids] * len(chunk))
            shifted = torch.tensor([i + 1 for i in chunk])
            seq = torch.arange(len(chunk))
            tensor[seq, shifted] = self.vocab["[MASK]"]
            with torch.inference_mode():
                values = (
                    self.model(input_ids=tensor).logits[seq, shifted].log_softmax(-1)
                )
            for row, i in enumerate(chunk):
                result[i] = {
                    c: float(values[row, self.vocab[c]])
                    for c in sorted(sets[i])
                    if c in self.vocab
                }
        return result


def candidate_sets(line):
    result = []
    for i, edges in enumerate(line["lattice"]):
        symbols = set(line["ranks"][i]) | {line["text"][i]}
        for edge in edges:
            symbols.update(edge["crop_scores"])
        result.append(symbols)
    return result


def language_scores(study, evidence):
    texts, pages = study.training_lines()
    ngram = NGram(texts)
    bert = None
    root = fetch_bert(study.out) if study.spec["bert"] else None
    result = {}
    for page, sheet in evidence.items():
        file = study.out / "context" / f"{page}.json"
        stamp = {
            "evidence": digest(study.out / "evidence" / f"{page}.json"),
            "bert": BERT_REVISION if root else None,
            "ngram_sha256": digest(
                study.audit.source.previous / "extra/sources/manifest.json"
            ),
            "version": 2,
        }
        if file.is_file():
            cached = read_json(file)
            if cached["stamp"] == stamp:
                result[page] = cached["lines"]
                continue
        if root and bert is None:
            bert = Bert(root)
        rows = []
        for line in sheet["lines"]:
            sets = candidate_sets(line)
            text = line["text"]
            rows.append(
                {
                    "ngram": [
                        ngram.scores(text, i, sorted(s)) for i, s in enumerate(sets)
                    ],
                    **(
                        {"bert": bert.compute(text, sets)}
                        if bert and sets
                        else {"bert": []}
                    ),
                }
            )
        write_json(file, {"stamp": stamp, "lines": rows})
        result[page] = rows
        print(f"Context {page}", flush=True)
    return result, {
        "pages": pages,
        "lines": len(texts),
        "characters": sum(map(len, texts)),
        "bert": BERT_REVISION if root else None,
    }
