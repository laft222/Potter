"""Display designed pen width while preserving separate editable centerlines."""

from io import BytesIO
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw

from ..data import atomic_bytes
from ..phase31.metrics import sample


def paths(document):
    return [
        (np.asarray(s["cubics"]), np.asarray(s["width"]))
        for g in document["glyphs"]
        for s in g["strokes"]
    ]


def outlines(document):
    for p, width in paths(document):
        xy = np.asarray(sample([p], spacing=1.4)[0])
        steps = np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
        keep = np.r_[True, np.diff(steps) > 1e-6]
        xy, steps = xy[keep], steps[keep]
        if len(xy) < 2:
            continue
        width = np.interp(steps / max(steps[-1], 1e-7), [0, 0.22, 0.72, 1], width)
        tangent = np.gradient(xy, axis=0)
        normal = tangent[:, ::-1] * [-1, 1]
        radius = width / 2
        normal *= radius[:, None] / np.maximum(
            np.linalg.norm(normal, axis=1)[:, None], 1e-6
        )
        yield xy, np.r_[xy + normal, (xy - normal)[::-1]], radius


def bounds(document):
    cloud = np.concatenate([p.reshape(-1, 2) for p, _ in paths(document)])
    return cloud.min(0) - 13, cloud.max(0) + 13


def raster(document, scale=1, *, centerlines=False, frame=None):
    lo, hi = bounds(document) if frame is None else frame
    if np.max((hi - lo) * scale) > 5500:
        raise ValueError("Page dimensions exceed rendering limit; add line breaks")
    size = tuple(np.ceil((hi - lo) * scale).astype(int))
    up = 3
    image = Image.new("RGB", (size[0] * up, size[1] * up), "white")
    pen = ImageDraw.Draw(image)
    for xy, polygon, rad in outlines(document):
        if centerlines:
            pen.line(
                [tuple(p) for p in (xy - lo) * scale * up],
                fill="#284c73",
                width=max(2, round(1.25 * scale * up)),
            )
            x, y = (xy[0] - lo) * scale * up
            pen.ellipse(
                (
                    x - 3 * scale * up,
                    y - 3 * scale * up,
                    x + 3 * scale * up,
                    y + 3 * scale * up,
                ),
                fill="#a33e42",
            )
        else:
            pen.polygon([tuple(q) for q in (polygon - lo) * scale * up], fill="#181c22")
            for p, r in ((xy[0], rad[0]), (xy[-1], rad[-1])):
                x, y = (p - lo) * scale * up
                r *= scale * up
                pen.ellipse((x - r, y - r, x + r, y + r), fill="#181c22")
    return image.resize(size, Image.Resampling.LANCZOS)


def svg(document, *, centerlines=False):
    lo, hi = bounds(document)
    w, h = hi - lo
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{lo[0]:.3f} {lo[1]:.3f} {w:.3f} {h:.3f}">',
        f"<title>{escape(document['text'])}</title>",
    ]
    if centerlines:
        for p, _ in paths(document):
            start = " ".join(f"{x:.3f}" for x in p[0, 0])
            spans = ["C " + " ".join(f"{x:.3f}" for x in seg[1:].ravel()) for seg in p]
            out.append(
                f'<path fill="none" stroke="#284c73" stroke-width="1.25" d="M {start} {" ".join(spans)}"/>'
            )
    else:
        out.append('<g fill="#181c22">')
        for xy, poly, rad in outlines(document):
            coords = " ".join(f"{x:.3f},{y:.3f}" for x, y in poly)
            out.append(f'<polygon points="{coords}"/>')
            for (x, y), r in ((xy[0], rad[0]), (xy[-1], rad[-1])):
                out.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r:.3f}"/>')
        out.append("</g>")
    return "\n".join([*out, "</svg>", ""])


def png(image, path):
    with BytesIO() as buf:
        image.save(buf, format="PNG", optimize=True)
        atomic_bytes(path, buf.getvalue())
