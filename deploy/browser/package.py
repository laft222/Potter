"""Stage static hosting assets without bundling source fonts or user files."""

import argparse
import hashlib
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "plotter/phase22/web"
WHEEL_HASH = "ecb1885f7c6363be2903f39d8584ed772bd055a2e92044f43d412780b1d4c283"
MODELS = (
    "runs/phase1.3/models/klee.json",
    "runs/phase2/models/klee-50.json.gz",
    "runs/phase2/models/klee.json.gz",
    "runs/phase2/split.json",
    "runs/phase2/teachers/klee/test.json.gz",
    "runs/phase2.1/writers/tegomin-base.json.gz",
    "runs/phase2.1/writers/tekitou-base.json.gz",
    "runs/phase2.1/writers/tegomin-50.json",
    "runs/phase2.1/writers/tekitou-50.json",
)
FIGURES = (
    "research.png", "research.svg", "pure-letter.png", "pure-letter.svg",
    "figure-data.json", "render-audit.json",
)
LICENSES = (
    "data/kanjivg-COPYING.txt", "data/phase1.2/TekitouPoem-OFL.txt",
    "data/phase1.2/NewTegomin-OFL.txt", "data/phase1.3/KleeOne-OFL.txt",
)


def package(out, wheel):
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != WHEEL_HASH:
        raise ValueError("svgpathtools wheel hash mismatch")
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    (out / "licenses").mkdir(exist_ok=True)
    for name in FIGURES:
        shutil.copyfile(ROOT / "runs/phase2.2" / name, out / "figures" / name)
    study = ROOT / "runs/phase2.3"
    if (study / "comparison.json").is_file():
        (out / "phase23").mkdir(exist_ok=True)
        for name in ("comparison.json", "repetition.json"):
            shutil.copyfile(study / name, out / "phase23" / name)
    for rel in LICENSES:
        shutil.copyfile(ROOT / rel, out / "licenses" / Path(rel).name)
    shutil.copyfile(ROOT / "data/kanjivg.zip", out / "kanjivg.zip")
    for name in ("worker.js", "transport.js"):
        shutil.copyfile(Path(__file__).with_name(name), out / name)
    shutil.copyfile(WEB / "style.css", out / "style.css")
    html = (WEB / "index.html").read_text(encoding="utf-8")
    html = html.replace('<script defer src="/app.js">', '<script defer src="/transport.js"></script><script defer src="/app.js">')
    html = html.replace('ローカル検証', 'ブラウザ内で生成')
    html = html.replace('<div id="workspace" aria-busy="true"></div>', '<div id="workspace" aria-busy="true"><p id="engine-loading" role="status">初回は筆跡エンジンとモデルを読み込みます…</p></div>\n<footer><a href="/licenses/index.html">基準データとライセンス</a></footer>')
    (out / "index.html").write_text(html, encoding="utf-8")
    js = (WEB / "app.js").read_text(encoding="utf-8")
    api = "async function api(path,payload){"
    if api not in js:
        raise ValueError("Plotter API adapter insertion point is missing")
    js = js.replace(api, api + "\n  if (window.plotterRequest) return window.plotterRequest(path,payload);", 1)
    js = js.replace("workspace.append(el('p',{class:'error'},e.message))", "workspace.replaceChildren(el('p',{class:'error'},e.message))")
    (out / "app.js").write_text(js, encoding="utf-8")
    with ZipFile(out / "engine.zip", "w", compression=ZIP_DEFLATED) as archive:
        sources = sorted((ROOT / "plotter").rglob("*.py"))
        for file in sources:
            archive.write(file, file.relative_to(ROOT))
        for rel in (*MODELS, "data/phase2/joyo.txt", "experiment.toml", "phase12.toml", "phase13.toml", "phase14.toml", "phase2.toml", "phase21.toml"):
            archive.write(ROOT / rel, rel)
        with ZipFile(wheel) as package:
            for info in package.infolist():
                if not info.is_dir():
                    archive.writestr("vendor/" + info.filename, package.read(info))
            license_file = next(info for info in package.namelist() if info.endswith("/LICENSE.txt"))
            (out / "licenses/svgpathtools-LICENSE.txt").write_bytes(package.read(license_file))
    shutil.copyfile(Path(__file__).with_name("licenses.html"), out / "licenses/index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    package(args.output, args.wheel)
