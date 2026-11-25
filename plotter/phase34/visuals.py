"""Render the same vector paths used in the numerical evaluation."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..data import atomic_bytes


def manuscript_crop(path, polygons):
    xy = np.concatenate([np.asarray(p) for p in polygons])
    with Image.open(path) as image:
        lo = np.maximum(np.floor(xy.min(0)).astype(int) - 2, 0)
        hi = np.minimum(np.ceil(xy.max(0)).astype(int) + 2, image.size)
        return image.crop((*lo, *hi)).convert("RGB")


def sheet(path, title, columns, rows, tile=(224, 134), *, shared=False):
    width, height = tile
    header = 51
    result = Image.new(
        "RGB", (width * len(columns), header + len(rows) * height), "#eaf0ed"
    )
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=12)
    draw.text((12, 8), title, fill="#17372e", font=font)
    for i, c in enumerate(columns):
        draw.text((i * width + 11, 33), c, fill="#17372e", font=small)
    for j, row in enumerate(rows):
        visible = [
            np.concatenate(paths) for image, paths, _ in row if image is None and paths
        ]
        extent = np.concatenate(visible) if visible and shared else None
        for i, (image, paths, caption) in enumerate(row):
            x, y = i * width, header + j * height
            draw.rectangle(
                (x + 4, y + 3, x + width - 5, y + height - 3),
                fill="#ffffff",
                outline="#c3d3cd",
            )
            if image is not None:
                source = image.convert("RGB")
                factor = min((width - 25) / source.width, (height - 32) / source.height)
                size = tuple(max(1, round(k * factor)) for k in source.size)
                stamp = source.resize(size, Image.Resampling.LANCZOS)
                result.paste(stamp, (x + (width - stamp.width) // 2, y + 7))
                if paths:
                    for p in paths:
                        pts = [
                            (
                                x + (width - stamp.width) // 2 + u * factor,
                                y + 7 + v * factor,
                            )
                            for u, v in p
                        ]
                        draw.line(pts, fill="#c34356", width=2)
            elif paths:
                extent_ = extent if extent is not None else np.concatenate(paths)
                lo, hi = extent_.min(0), extent_.max(0)
                span = np.maximum(hi - lo, 1)
                scale = min((width - 24) / span[0], (height - 31) / span[1])
                origin = np.array([x + (width - span[0] * scale) / 2, y + 7])
                for p in paths:
                    coords = [tuple(q) for q in (p - lo) * scale + origin]
                    if len(coords) > 1:
                        draw.line(coords, fill="#142f28", width=2, joint="curve")
            draw.text((x + 11, y + height - 20), caption, fill="#17372e", font=small)
    data = BytesIO()
    result.save(data, format="PNG")
    atomic_bytes(path, data.getvalue())
