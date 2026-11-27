"""Optional offline OCR as a separate quality check."""

import shutil
from pathlib import Path
from subprocess import CalledProcessError, TimeoutExpired
from tempfile import TemporaryDirectory

from ..data import atomic_bytes, digest, download
from ..natural_hand.assets import ASSETS, TESS
from ..natural_hand.evaluate import cer, recognize_tesseract

MODELS = ("jpn.traineddata", "jpn_vert.traineddata")


def prepare(folder):
    for name in MODELS:
        file = folder / name
        expected = ASSETS[name]
        if not file.is_file():
            atomic_bytes(file, download(f"{TESS}/{name}", expected, 20 * 1024**2))
        if digest(file) != expected:
            raise ValueError(f"OCRモデルのチェックサムが一致しません: {name}")


def available(folder):
    return shutil.which("tesseract") is not None and all(
        (folder / name).is_file() for name in MODELS
    )


def inspect(image, expected, vertical, folder: Path):
    if not available(folder):
        raise ValueError(
            "OCRを使うにはTesseractをインストールし、plotter-studio prepare --ocr を実行してください。"
        )
    try:
        with TemporaryDirectory(prefix="plotter-ocr-") as root:
            p = Path(root) / "page.png"
            image.save(p)
            text = recognize_tesseract(p, folder, vertical).strip()
    except (CalledProcessError, TimeoutExpired) as exc:
        raise ValueError("OCRでこのページを読み取れませんでした。") from exc
    return {
        "text": text,
        "cer": cer(expected, text),
        "recognizer": "Tesseract / jpn_vert" if vertical else "Tesseract / jpn",
    }
