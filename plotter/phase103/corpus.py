"""Prepare separate JaWildText manuscript lines for the Phase 10.3 experiment."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from ..phase102.evaluate import build_sample
from ..studio.service import Service

SPLIT = {
    "jawild_8": (("50", "43"), ("61", "36")),
    "jawild_7": (("22",), ("34",)),
    "jawild_3": (("63",), ("55",)),
}
ROOT = Path("runs/phase3.0/sources")
OUTPUT = Path("runs/phase10.3")


def load_pages():
    source = json.loads((ROOT / "manifest.json").read_text())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    service = Service("phase50.toml")

    def prepare(pair):
        writer, page = pair
        if source["pages"][page]["writer"] != writer:
            raise ValueError(f"Writer mismatch on page {page}")
        saved = OUTPUT / f"page-{page}.json"
        if not saved.is_file():
            folder = OUTPUT / f"crop-{page}"
            folder.mkdir(exist_ok=True)
            lines = []
            for i in range(2):
                try:
                    audit, profile = build_sample(service, ROOT, source, folder, page, i)
                    lines.append({"audit": audit, "profile": profile, "line": i})
                except ValueError as error:
                    print(f"{page}/{i}: {error}", flush=True)
            if not lines:
                raise ValueError(f"No usable samples on {page}")
            saved.write_text(json.dumps(lines, ensure_ascii=False))
        return page, json.loads(saved.read_text())

    try:
        pairs = [(w, p) for w, (train, test) in SPLIT.items() for p in (*train, *test)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            return dict(pool.map(prepare, pairs))
    finally:
        service.close()


if __name__ == "__main__":
    for page, entries in load_pages().items():
        print(page, [len(row["profile"]["samples"]) for row in entries], flush=True)
