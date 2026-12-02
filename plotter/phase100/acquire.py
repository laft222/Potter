"""Fetch the public Stroke LOD IDs pinned by the Phase 10.0 study."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("docs/phase10.0-results/capture-manifest.json"),
    )
    parser.add_argument("--out", type=Path, default=Path("runs/phase10.0/sources/lod"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    registry = json.loads(args.manifest.read_text())

    def fetch(item):
        char, ids = item
        path = args.out / f"{ord(char):04x}.json"
        if path.is_file():
            source = json.loads(path.read_text())
        else:
            query = urlencode({"format": "jsonld", "character": char})
            with urlopen(
                "https://strokelod.watneru.com/api/export?" + query, timeout=25
            ) as response:
                source = json.loads(response.read(3 * 1024 * 1024))
        by_id = {r["@id"]: r for r in source}
        if not set(ids) <= by_id.keys():
            raise ValueError(f"Published captures changed for {char}")
        rows = [by_id[identity] for identity in ids]
        path.write_text(json.dumps(rows, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, registry.items()))


if __name__ == "__main__":
    main()
