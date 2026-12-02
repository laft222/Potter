"""Build compact, attributed glyph and spacing priors without held page input."""

import argparse
import json
import tomllib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..data import read_json
from ..observed_hand.engine import smooth_curve
from ..phase2.data import estimate, warp_glyph
from ..phase70.hand import guards, paths
from ..rhythm import corpus
from ..studio.service import Service
from .glyphs import curve_set, paired_bounds, role_key, role_partitions
from .spacing import CLASS_WIDTH, kind

PHOTO = "https://huggingface.co/datasets/llm-jp/jawildtext/tree/627ca7ea7c224ffe1accff8737991fc2240784fa"
LOD = "https://strokelod.watneru.com/export"
KLEE = "https://github.com/fontworks-fonts/Klee"
VIDEO = "https://github.com/kanjialive/kanji-data-media/tree/e1e24d39fc43e839948a8c7e99743b0994dedad5"


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def observations(root, out, spec):
    cache = out / "observations.json"
    if cache.is_file():
        cached = read_json(cache)
        if {row["page"] for row in cached if row["split"] == "test"} == set(
            spec["layout_test"]
        ) and all("center_steps" in row for row in cached):
            return cached
    extras = root / spec["layout_corpus"] / "sources"
    vertical = read_json(extras / "vertical-manifest.json")
    prior = read_json(root / "runs/phase2.9/extra/sources/manifest.json")["pages"]
    held = root / "runs/phase3.0/sources"
    pages = read_json(held / "manifest.json")["pages"]
    selected = set(spec["layout_test"])
    held_writers = {pages[page]["writer"] for page in selected}
    jobs = []
    for page in corpus.TRAIN + corpus.VALID:
        if page in vertical:
            image, record = extras / f"{page}.jpg", vertical[page]
        else:
            image, record = (
                root / f"runs/teacher-retraining/sources/{page}.jpg",
                prior.get(page),
            )
        if (
            record is not None
            and image.is_file()
            and record["writer"] not in held_writers
        ):
            jobs.append(
                (image, record, page, "train" if page in corpus.TRAIN else "validation")
            )
    jobs.extend((held / f"{p}.jpg", pages[p], p, "test") for p in sorted(selected))
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [line for page in pool.map(corpus.observe, jobs) for line in page]
    assert {r["writer"] for r in rows if r["split"] == "test"}.isdisjoint(
        r["writer"] for r in rows if r["split"] == "train"
    )
    write(cache, rows)
    return rows


def fit_layout(rows):
    model = {}
    for axis, direction in enumerate(("horizontal", "vertical")):
        group = [
            r for r in rows if r["direction"] == direction and r["split"] == "train"
        ]
        types = sorted(CLASS_WIDTH)
        features, target, examples = [], [], []
        baseline, by_char = defaultdict(list), defaultdict(list)
        for row in group:
            text = row["text"]
            for c, value in zip(text, row["values"], strict=True):
                baseline[kind(c)].append(value[2] * 0.79)
                by_char[c].append(value[2] * 0.79)
            for (a, b), step in zip(pairwise(text), row["center_steps"], strict=True):
                if not 0.25 < step < 2.30:
                    continue
                l, r = kind(a), kind(b)
                residual = (
                    step * 0.79
                    - 0.10
                    - (CLASS_WIDTH[l][axis] + CLASS_WIDTH[r][axis]) * 0.5
                )
                features.append([(l == k) * 0.5 + (r == k) * 0.5 for k in types])
                target.append(np.clip(residual, -0.45, 0.35))
                examples.append((a, b))
        x, y = np.asarray(features).reshape(-1, len(types)), np.asarray(target)
        delta = np.clip(
            np.linalg.solve(x.T @ x + np.eye(len(types)) * 11, x.T @ y), -0.15, 0.12
        )
        pair, char = defaultdict(list), defaultdict(list)
        for (a, b), remainder in zip(examples, y - x @ delta, strict=True):
            pair[kind(a) + "/" + kind(b)].append(remainder)
            char[a].append(remainder)
            char[b].append(remainder)
        classes = {
            typ: {
                "advance_delta": float(d),
                "baseline": float(np.clip(np.median(baseline[typ]), -0.12, 0.12))
                if baseline[typ]
                else 0.0,
            }
            for typ, d in zip(types, delta, strict=True)
        }
        characters = {}
        for c, samples in by_char.items():
            if len(samples) < 7 or len(char[c]) < 12:
                continue
            base = classes[kind(c)]
            n = len(samples)
            characters[c] = {
                "advance_delta": float(
                    np.clip(
                        base["advance_delta"] + np.median(char[c]) * n / (n + 22),
                        -0.17,
                        0.15,
                    )
                ),
                "baseline": float(
                    np.clip(
                        (n * np.median(samples) + 12 * base["baseline"]) / (n + 12),
                        -0.12,
                        0.12,
                    )
                ),
                "count": n,
            }
        model[direction] = {
            "pages": sorted({r["page"] for r in group}),
            "writers": sorted({r["writer"] for r in group}),
            "lines": len(group),
            "pairs_n": len(y),
            "classes": classes,
            "characters": characters,
            "pairs": {
                k: float(np.clip(np.median(v) * len(v) / (len(v) + 28), -0.11, 0.10))
                for k, v in pair.items()
                if len(v) >= 8
            },
        }
    return {"schema": "potter-phase90-layout/1", "directions": model}


def pack(curves, source, identity, order, **meta):
    return {
        "curves": [p.round(4).tolist() for p in curves],
        "source": source,
        "id": identity,
        "order": order,
        **meta,
    }


def order_matches(old, new):
    if len(old) != len(new):
        return False
    p, q = paths(old), paths(new)
    err = np.linalg.norm(p[:, None] - q[None], axis=-1).mean(-1)
    reverse = np.linalg.norm(p[:, None] - q[None, :, ::-1], axis=-1).mean(-1)
    # A diagonal correspondence must be close to the best match in both directions.
    return bool(np.all(np.diag(err) <= np.minimum(err, reverse).min(1) + 5.0))


def admissible(old, new, limit):
    if not new or not order_matches(old, new):
        return False
    cloud = paths(new).reshape(-1, 2)
    return bool(
        np.isfinite(cloud).all()
        and (cloud >= 0).all()
        and (cloud <= 100).all()
        and not guards(old, new, ())
        and paired_bounds(old, new) <= limit
    )


def choose_paper(root, spec, baseline):
    found, rejects = defaultdict(list), Counter()
    expected_train = set(spec["paper_glyph_train"])
    for file in sorted((root / spec["paper_cases"]).glob("*.json")):
        if file.name.split("-")[0] not in expected_train:
            continue
        case = json.loads(file.read_text())
        c = case["character"]
        if (
            not case["high"]
            or case["label_disagreement"] is not False
            or case["prior_crop_rejection"]
            or c not in baseline
        ):
            continue
        restored = case["methods"].get("A")
        if not restored or not restored["cell_cubics"]:
            continue
        new = tuple(np.asarray(p) for p in restored["cell_cubics"])
        if not admissible(curve_set(baseline[c]), new, 10.0):
            rejects["paper"] += 1
            continue
        score = restored["scores"]["skeleton_chamfer_100"]
        found[c].append(
            (
                score,
                pack(
                    new,
                    "JaWildText inferred",
                    case["id"],
                    "template prior",
                    writer=case["writer"],
                    page=case["page"],
                ),
            )
        )
    return {c: min(rows, key=lambda x: x[0])[1] for c, rows in found.items()}, rejects


def choose_online(root, baseline, rejects):
    found = defaultdict(list)
    for rel in (
        "observed-hand-results/strokelod-xy.json",
        "online-composition-results/strokelod-additions.json",
    ):
        for row in read_json(root / "docs" / rel):
            c = row["character"]
            if c not in baseline or not row["paths"]:
                continue
            old = curve_set(baseline[c])
            samples = [np.asarray(p) for p in row["paths"]]
            xy = np.concatenate(samples)
            low, high = xy.min(0), xy.max(0)
            target = paths(old).reshape(-1, 2)
            scale = min(np.ptp(target, axis=0).max(), 86) / max(1, (high - low).max())
            new = tuple(
                smooth_curve(
                    (p - (low + high) / 2) * scale + (target.min(0) + target.max(0)) / 2
                )
                for p in samples
            )
            if admissible(old, new, 11.0):
                found[c].append((new, row["id"]))
            else:
                rejects["online"] += 1
    result = {}
    for c, options in found.items():

        def cost(option, options=options):
            return np.median([paired_bounds(option[0], peer[0]) for peer in options])

        new, identity = min(options, key=cost)
        result[c] = pack(
            new,
            "Stroke LOD observed XY",
            identity,
            "observed coordinates and pen order",
            candidates=len(options),
        )
    return result


def video_teachers(root, spec, baseline):
    source = root / spec["video_traces"]
    if sha256(source.read_bytes()).hexdigest() != spec["video_sha256"]:
        raise ValueError(
            "The reconstructed Kanji alive trace pack differs from the pinned input"
        )
    result = {}
    for row in read_json(source):
        char = row["character"]
        if char not in baseline:
            continue
        old = curve_set(baseline[char])
        sample = [np.asarray(p) for p in row["paths"]]
        if not sample or min(row["direction_frame_difference"], default=0) < 0.75:
            continue
        target = paths(old).reshape(-1, 2)
        cloud = np.concatenate(sample)
        span = np.ptp(cloud, axis=0).max()
        scale = min(np.ptp(target, axis=0).max(), 88) / max(1, span)
        new = tuple(
            smooth_curve(
                (p - (cloud.min(0) + cloud.max(0)) / 2) * scale
                + (target.min(0) + target.max(0)) / 2
            )
            for p in sample
        )
        if admissible(old, new, 10.0):
            result[char] = pack(
                new, "Kanji alive video", row["asset"], "frame-sequence inferred"
            )
    return result


def choose_font(root, spec, engine, baseline, rejects):
    path = root / spec["klee"]
    if (
        not path.is_file()
        or sha256(path.read_bytes()).hexdigest() != spec["klee_sha256"]
    ):
        raise ValueError("Klee One Regular is missing or differs from the pinned input")
    from fontTools.ttLib import TTFont

    with TTFont(path, lazy=True) as face:
        cmap = set(face.getBestCmap())
    font = ImageFont.truetype(str(path), 104)
    result = {}
    for c, slot in baseline.items():
        if not engine.reference.has(c) or ord(c) not in cmap:
            continue
        image = Image.new("L", (120, 120), 255)
        ImageDraw.Draw(image).text((60, 60), c, font=font, fill=0, anchor="mm")
        glyph = engine.reference.read(c)
        try:
            fit = estimate(glyph, np.asarray(image) < 127)
            new = tuple(warp_glyph(glyph, fit["global"], fit["local"]))
        except (ValueError, np.linalg.LinAlgError):
            rejects["klee"] += 1
            continue
        if admissible(curve_set(slot), new, 12.0):
            result[c] = pack(
                new, "Klee One inferred", f"KleeOne:{ord(c):04x}", "template prior"
            )
        else:
            rejects["klee"] += 1
    return result


def fit_roles(sources, baseline, withheld):
    rows = defaultdict(list)
    # Keep source balance and require more than one host character. The
    # observations are component-space residuals, never averaged raw strokes.
    for method in ("paper", "online", "klee", "video"):
        for c, entry in sources[method].items():
            if c in withheld:
                continue
            slot = baseline[c]
            if len(slot["components"]) < 2:
                continue
            p, q = (
                paths(curve_set(slot)),
                paths([np.asarray(x) for x in entry["curves"]]),
            )
            for part, indices in role_partitions(slot):
                a, b = p[indices].reshape(-1, 2), q[indices].reshape(-1, 2)
                vector = np.r_[
                    b.mean(0) - a.mean(0),
                    np.log(
                        np.maximum(2, np.ptp(b, axis=0))
                        / np.maximum(2, np.ptp(a, axis=0))
                    ),
                ]
                key = role_key(part)
                for name in (key, part["name"] + "/" + key):
                    rows[name].append((method, c, vector))
    model = {}
    for key, records in rows.items():
        chars = len({c for _, c, _ in records})
        groups = defaultdict(list)
        for source, _, residual in records:
            groups[source].append(residual)
        if chars < 4 or len(groups) < 2:
            continue
        med = (
            np.median([np.median(v, axis=0) for v in groups.values()], axis=0)
            * chars
            / (chars + 5)
        )
        model[key] = {
            "shift": med[:2].round(5).tolist(),
            "log_scale": med[2:].round(5).tolist(),
            "characters": chars,
            "observations": len(records),
            "source_counts": {k: len(v) for k, v in groups.items()},
        }
    return model


def train_teachers(root, spec):
    service = Service(root / spec["studio"])
    try:
        shaper = service.shapers["phase81"]
        cfg = service.normalize(
            {
                "settings": {
                    "glyph_engine": "phase81",
                    "shape_mode": "fixed",
                    "variation": 0,
                }
            }
        )["settings"]
        case_chars = set()
        for file in (root / spec["paper_cases"]).glob("*.json"):
            if file.name.split("-")[0] in spec["paper_glyph_train"]:
                row = json.loads(file.read_text())
                if row["high"] and row["label_disagreement"] is False:
                    case_chars.add(row["character"])
        online_chars = set()
        for name in (
            "observed-hand-results/strokelod-xy.json",
            "online-composition-results/strokelod-additions.json",
        ):
            online_chars.update(
                row["character"] for row in read_json(root / "docs" / name)
            )
        focus = spec["focus"] + spec["source_focus"] + spec["components"]
        withheld = set(spec["holdout"])
        learn_chars = set(spec["role_train_characters"]) - withheld
        chars = sorted(case_chars | online_chars | set(focus) | learn_chars)
        baseline = {}
        for c in chars:
            if c.strip() and shaper.supported(c):
                baseline[c] = next(
                    shaper.shape_line(c, cfg, lambda *_: {}, 0, lambda: None)
                )
        paper, rejects = choose_paper(root, spec, baseline)
        online = choose_online(root, baseline, rejects)
        klee_allowed = {
            c: baseline[c] for c in sorted(set(focus) - withheld) if c in baseline
        }
        klee = choose_font(root, spec, shaper, klee_allowed, rejects)
        sources = {"paper": paper, "online": online, "klee": klee}
        video = video_teachers(
            root, spec, {c: baseline[c] for c in learn_chars if c in baseline}
        )
        roles = fit_roles(sources | {"video": video}, baseline, withheld)
        return {
            "schema": "potter-phase90-teachers/1",
            "licenses": {
                "paper": ["Apache-2.0", PHOTO],
                "online": ["CC BY 4.0", LOD],
                "klee": ["SIL OFL 1.1", KLEE],
                "reference": ["CC BY-SA 3.0", shaper.provenance],
                "video": ["CC BY 4.0", VIDEO],
            },
            "sources": sources,
            "roles": roles,
            "video_role_characters": {char: row["id"] for char, row in video.items()},
            "train_paper_pages": spec["paper_glyph_train"],
            "withheld": sorted(withheld),
            "rejections": dict(rejects),
        }
    finally:
        service.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("phase90.toml"))
    cli.add_argument("--out", type=Path, default=Path("runs/phase9.0"))
    opts = cli.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    spec = tomllib.loads(opts.config.read_text())["study"]
    root = opts.config.resolve().parent
    write(
        opts.out / "layout-model.json", fit_layout(observations(root, opts.out, spec))
    )
    write(opts.out / "teachers.json", train_teachers(root, spec))


if __name__ == "__main__":
    main()
