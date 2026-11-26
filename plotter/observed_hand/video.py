"""Recover ordered centerlines from Kanji alive videos and cumulative stroke masks."""

import argparse
import csv
import io
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from ..data import atomic_bytes, digest, download, write_json
from ..stroke_evaluate import export_csv
from .corpus import clean, resample

REVISION = "e1e24d39fc43e839948a8c7e99743b0994dedad5"
URL = f"https://raw.githubusercontent.com/kanjialive/kanji-data-media/{REVISION}"
FILES = {
    "kanjialive-video.zip": (
        "kanji-animations/animations-mp4.zip",
        "76fbc3abfb80d88498fbd23e5d19d2d027e2c47b2be1fe3ab554d62cb2fc1fee",
    ),
    "kanjialive-strokes.zip": (
        "kanji-strokes/kanji_strokes.zip",
        "6198c54446651fd244aa91a7abf9c378f1bad7d54eaf6385bdabc24a4ffbcac8",
    ),
    "kanjialive.csv": (
        "language-data/ka_data.csv",
        "7b463876a0837bfb1f754a4e1bec43617b62f92b9839bbdf060d6ad0d8dbaf65",
    ),
}
SIZE = 248
CONNECTED = np.ones((3, 3), dtype=bool)
VIDEO = None
STROKES = None


def acquire_video(directory):
    for filename, (remote, sha) in FILES.items():
        dest = directory / filename
        if not dest.is_file():
            atomic_bytes(dest, download(f"{URL}/{remote}", sha, 16 * 1024**2))
        if digest(dest) != sha:
            raise ValueError(f"Unexpected Kanji alive data hash: {filename}")


def setup(directory):
    import cv2

    global VIDEO, STROKES
    cv2.setNumThreads(1)
    VIDEO = ZipFile(directory / "kanjialive-video.zip")
    STROKES = ZipFile(directory / "kanjialive-strokes.zip")


def observed_ink(data):
    import cv2

    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(data)
        f.flush()
        video = cv2.VideoCapture(f.name)
        fps = video.get(cv2.CAP_PROP_FPS)
        first = np.full((SIZE, SIZE), -1, dtype=np.int16)
        previous = total = None
        i = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if frame.shape[:2] != first.shape:
                video.release()
                raise ValueError("Unexpected video resolution")
            black = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) < 140
            if previous is not None:
                first[(first < 0) & black & previous] = i - 1
                total = black & previous
            previous = black
            i += 1
        video.release()
    if total is None or not fps:
        raise ValueError("No readable video")
    first[~total] = -1
    return first, total, float(fps)


def mask_svg(content):
    from cairosvg import svg2png

    with Image.open(
        io.BytesIO(svg2png(bytestring=content, output_width=SIZE, output_height=SIZE))
    ) as image:
        return np.asarray(image.convert("RGBA"))[..., 3] >= 128


def trunk(points):
    if len(points) < 3:
        return points
    table = {tuple(p): i for i, p in enumerate(points)}
    links = []
    for i, (x, y) in enumerate(points):
        for dx, dy in ((0, 1), (1, -1), (1, 0), (1, 1)):
            other = table.get((x + dx, y + dy))
            if other is not None:
                links.append((i, other, (dx * dx + dy * dy) ** 0.5))
    if not links:
        return points
    a, b, lengths = map(np.asarray, zip(*links, strict=True))
    graph = coo_matrix((lengths, (a, b)), shape=(len(points), len(points))).tocsr()
    distance = dijkstra(graph, directed=False, indices=0)
    start = int(np.argmax(np.where(np.isfinite(distance), distance, -1)))
    distance, prior = dijkstra(
        graph, directed=False, indices=start, return_predecessors=True
    )
    end = int(np.argmax(np.where(np.isfinite(distance), distance, -1)))
    route = [end]
    while route[-1] != start:
        route.append(int(prior[route[-1]]))
    return points[route[::-1]]


def recover_stroke(new_ink, first, confirmed):
    # Dilate only to assign frame times to the potrace mask. The stroke itself stays in its original geometry.
    valid = new_ink & confirmed & (first >= 0)
    times = first[valid]
    if len(times) < 5 or not new_ink.any():
        raise ValueError("Too little ink visible for a stroke")
    start, end = np.quantile(times, [0.12, 0.94])
    # Neighboring cumulative masks can shift by a pixel. Remove early remnants
    # that were visibly written before this stroke, while keeping its ink interior.
    current = valid & (first >= start - 2)
    organized = skeletonize(current)
    segments, n = label(organized, CONNECTED)
    nearest = distance_transform_edt(
        ~current, return_distances=False, return_indices=True
    )
    direction = first[tuple(nearest)]
    paths = []
    for i in range(1, n + 1):
        y, x = np.nonzero(segments == i)
        route = trunk(np.column_stack((x, y)))
        if len(route) < 5:
            continue
        t = direction[route[:, 1], route[:, 0]]
        span = max(1, len(t) // 4)
        if np.mean(t[:span]) > np.mean(t[-span:]):
            route = route[::-1]
        paths.append((float(np.median(t)), route))
    if not paths:
        y, x = np.nonzero(current)
        return np.array([[x.mean(), y.mean()]]), (float(start), float(end)), 0.0, None
    paths.sort(key=lambda p: p[0])
    joined = [paths[0][1]]
    bridge = 0.0
    for _, p in paths[1:]:
        normal = float(np.linalg.norm(joined[-1][-1] - p[0]))
        reverse = float(np.linalg.norm(joined[-1][-1] - p[-1]))
        # Frame-order evidence dominates unless the two endpoints appeared together.
        if len(p) < 7 and reverse + 2 < normal:
            p, normal = p[::-1], reverse
        if normal > 5 and len(p) < 5:
            continue
        bridge = max(bridge, normal)
        joined.append(p)
    route = clean(np.concatenate(joined))
    if len(route) == 1:
        signed = None
    else:
        t = direction[route[:, 1].astype(int), route[:, 0].astype(int)]
        k = max(1, len(t) // 5)
        signed = float(np.mean(t[-k:]) - np.mean(t[:k]))
        if signed < 0:
            route = route[::-1]
    length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
    p = resample(route, min(36, max(3, round(length / 4)))) if len(route) > 1 else route
    return (
        p,
        (float(start), float(end)),
        bridge,
        None if signed is None else abs(signed),
    )


def asset(job):
    char, name, count = job
    key = (char, name)
    try:
        frames, video, fps = observed_ink(VIDEO.read(f"kanji-animations/{name}_00.mp4"))
        previous = np.zeros_like(video)
        paths, bands, bridges, direction = [], [], [], []
        support_mask = binary_dilation(video, iterations=1)
        for i in range(1, count + 1):
            stage = mask_svg(STROKES.read(f"kanji_strokes/{name}_{i}.svg"))
            new_ink = stage & ~binary_dilation(previous, iterations=1)
            path, band, bridge, certainty = recover_stroke(
                new_ink, frames, support_mask
            )
            paths.append(path)
            bands.append(band)
            bridges.append(bridge)
            direction.append(certainty)
            previous = stage
        silhouette_iou = float(
            (previous & video).sum() / max(1, (previous | video).sum())
        )
        order_misses = sum(a[0] > b[0] + 2 for a, b in pairwise(bands))
        display = Image.new("1", (SIZE, SIZE))
        draw = ImageDraw.Draw(display)
        for path in paths:
            if len(path) > 1:
                draw.line([tuple(p) for p in path], fill=1, width=6)
            else:
                x, y = path[0]
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=1)
        predicted = np.asarray(display, dtype=bool)
        support = float(
            (predicted & binary_dilation(video, iterations=2)).sum()
            / max(1, predicted.sum())
        )
        ink_coverage = float(
            (video & binary_dilation(predicted, iterations=3)).sum()
            / max(1, video.sum())
        )
        ambiguous = sum(t is not None and t < 0.65 for t in direction)
        accepted = (
            silhouette_iou > 0.77
            and not order_misses
            and max(bridges) < 27
            and support >= 0.84
            and ink_coverage >= 0.83
            and ambiguous <= max(1, count // 5)
        )
        statistics = {
            "character": char,
            "asset": name,
            "strokes": count,
            "accepted": int(accepted),
            "mask_video_iou": silhouette_iou,
            "path_on_ink": support,
            "ink_covered": ink_coverage,
            "direction_unclear": ambiguous,
            "order_violations": order_misses,
            "largest_bridge": max(bridges),
            "failure": "",
        }
        pack = (
            {
                "character": char,
                "asset": name,
                "fps": fps,
                "paths": [p.round(3).tolist() for p in paths],
                "frame_ranges": bands,
                "direction_frame_difference": direction,
            }
            if accepted
            else None
        )
        return statistics, pack
    except (KeyError, ValueError) as err:
        return {
            "character": key[0],
            "asset": key[1],
            "strokes": count,
            "accepted": 0,
            "failure": str(err),
        }, None


def prepare_video(root, workers=4, only=""):
    out = root / "runs/online-composition"
    source = out / "sources"
    acquire_video(source)
    with (source / "kanjialive.csv").open(encoding="utf-8-sig") as stream:
        jobs = [
            (r["kanji"], r["kname"], int(r["kstroke"]))
            for r in csv.DictReader(stream)
            if not only or r["kanji"] in only
        ]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=setup, initargs=(source,)
    ) as pool:
        results = list(pool.map(asset, jobs, chunksize=5))
    rows, accepted = zip(*results, strict=True)
    pack = [r for r in accepted if r]
    suffix = "-pilot" if only else ""
    write_json(out / f"video-traces{suffix}.json", pack)
    export_csv(out / f"video-audit{suffix}.csv", rows)
    print(f"{len(pack)}/{len(rows)} clips pass reconstruction checks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--only", default="", help="Restrict the audit to these characters"
    )
    args = parser.parse_args()
    prepare_video(Path.cwd(), args.workers, args.only)


if __name__ == "__main__":
    main()
