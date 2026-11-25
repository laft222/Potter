"""Read the locked support split and verify original pages before reconstruction."""

import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

from ..data import atomic_bytes, digest, read_json
from ..phase26.external import ENDPOINT, REVISION


def validate_split(support, queries):
    qpages = {r["source_page"] for r in queries}
    qhashes = {r["image_sha256"] for r in queries}
    qids = {r["sample"] for r in queries}
    qchars = {r["character"] for r in queries}
    for row in support:
        if (
            row["source_page"] in qpages
            or row["image_sha256"] in qhashes
            or row["sample"] in qids
            or row["character"] in qchars
        ):
            raise ValueError(
                "Support must be disjoint from the held pages and characters"
            )


def fetch_support(rows, manifest, output):
    pages = {r["source_page"]: r["image_sha256"] for r in rows}
    data = read_json(manifest)
    if data["revision"] != REVISION or data["license"] != "Apache-2.0":
        raise ValueError("Unexpected support manifest provenance")
    for row in rows:
        entry = data["pages"][row["source_page"]]
        if (
            entry["sha256"] != row["image_sha256"]
            or entry["writer"] != row["writer"]
            or entry["role"] != "fit"
        ):
            raise ValueError("Unexpected page assignment")
    root = output / "sources"
    paths = {p: root / f"{p}.jpg" for p in pages}
    missing = [p for p, path in paths.items() if not path.is_file()]
    if missing:
        with urlopen(ENDPOINT, timeout=45) as response:
            assets = {
                r["row"]["image_id"]: r["row"]["image"]["src"]
                for r in json.load(response)["rows"]
            }

        def acquire(page):
            url = assets[page]
            if REVISION not in url.split("?")[0]:
                raise ValueError("JaWildText download revision changed")
            with urlopen(url, timeout=60) as response:
                image = response.read(18 * 1024**2 + 1)
            if len(image) > 18 * 1024**2:
                raise ValueError("Source exceeds the image limit")
            atomic_bytes(paths[page], image)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(acquire, missing))
    for p, path in paths.items():
        if digest(path) != pages[p]:
            raise ValueError(f"JaWildText original image changed for page {p}")
    return paths
