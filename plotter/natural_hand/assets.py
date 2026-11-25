"""Pinned OFL fonts and optional independent recognition assets."""

from ..data import atomic_bytes, digest, download

FONTS = "https://raw.githubusercontent.com/google/fonts/b46ed7e334ae7aaf3c6b9c446e087d57de39ff7d/ofl"
TESS = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/e12c65a915945e4c28e237a9b52bc4a8f39a0cec"
ASSETS = {
    "kleeone/KleeOne-Regular.ttf": "bf4063f030cc2ae6adf0a11424a1888e5c0eb4438f1f6d02f52294af868e9b3a",
    "kleeone/OFL.txt": "e376b0df8e8a2345a9533db6f0a5333a1107975569ad9d1973a7ee557161ca38",
    "yomogi/Yomogi-Regular.ttf": "ec280f473a03187292905618f24fdb08a6dcbf8620b52637e3b589fe745259b9",
    "yomogi/OFL.txt": "bc0330d5973ab1f200553f51b4cb4ef11b81187fdcd0249f7f83992726c02a48",
    "yuseimagic/YuseiMagic-Regular.ttf": "82098615f39ed9da6a8ccc674b9006e49c70dd5b775a7a1697f6bedd22ce25a2",
    "yuseimagic/OFL.txt": "c74e8c47951ddd9c902f07097761cfa0457993e28d8e1e946e273c0250be77c9",
    "jpn.traineddata": "36bdf9ac823f5911e624c30d0553e890b8abc7c31a65b3ef14da943658c40b79",
    "jpn_vert.traineddata": "1258be6eb2a9851f18043234ad18cca13ed32690bfff62b335c898bbea371548",
}


def acquire(root, include_ocr=False):
    for name, checksum in ASSETS.items():
        ocr = name.endswith(".traineddata")
        if ocr and not include_ocr:
            continue
        file = root / name.replace("/", "-")
        if not file.is_file():
            atomic_bytes(
                file,
                download(f"{TESS if ocr else FONTS}/{name}", checksum, 20 * 1024**2),
            )
        if digest(file) != checksum:
            raise ValueError(f"Unexpected asset hash: {name}")
