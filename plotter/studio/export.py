"""Print-size exports with a clear separation between ink and centerlines."""

from io import BytesIO
from xml.sax.saxutils import escape
from zlib import compress

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from ..phase40.ink import raster
from .project import background_image


def paper_size(settings, dpi):
    return tuple(round(settings[k] * dpi / 25.4) for k in ("width", "height"))


def paper(project, dpi):
    cfg = project["settings"]
    size = paper_size(cfg, dpi)
    image = Image.new("RGB", size, "white")
    if project["background"]:
        bg = background_image(project["background"]).resize(
            size, Image.Resampling.LANCZOS
        )
        image.paste(bg, mask=bg.getchannel("A"))
    if cfg["ruling"] == "none":
        return image
    p = dpi / 25.4
    pen = ImageDraw.Draw(image)
    left, top = cfg["left"] * p, cfg["top"] * p
    right, bottom = (
        (cfg["width"] - cfg["right"]) * p,
        (cfg["height"] - cfg["bottom"]) * p,
    )
    step, cell = (cfg["size"] + cfg["line_gap"]) * p, cfg["size"] * p
    if cfg["direction"] == "horizontal" or cfg["ruling"] == "grid":
        y = top + (cell if cfg["direction"] == "horizontal" else step)
        while y <= bottom + 0.1:
            pen.line((left, y, right, y), fill="#e2e4dc")
            y += step
    if cfg["direction"] == "vertical" or cfg["ruling"] == "grid":
        x = right - (cell if cfg["direction"] == "vertical" else step)
        while x >= left - 0.1:
            pen.line((x, top, x, bottom), fill="#e2e4dc")
            x -= step
    return image


def print_page(project, track, film, dpi, check):
    background = paper(project, dpi)
    if not track["events"]:
        return background
    ink = raster(
        track,
        film,
        track["frame_units"],
        dpi / 254,
        supersample=1 if background.width * background.height > 3_000_000 else 2,
        check=check,
    )
    if ink.size != background.size:
        ink = ink.crop((0, 0, *background.size))
    return ImageChops.multiply(background, ink)


def png(image, dpi):
    out = BytesIO()
    image.save(out, format="PNG", dpi=(dpi, dpi))
    return out.getvalue()


def center_svg(document, settings, source, imported=None):
    width, height = settings["width"], settings["height"]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" height="{height}mm" viewBox="0 0 {width} {height}">',
        f"<title>Plotter Studio — {escape(str(document['text'][:100]))}</title>",
        f"<desc>XY in mm; x right, y down. Centerlines only. {escape(source.get('attribution', ''))} {escape(source.get('license', ''))}</desc>",
        '<g fill="none" stroke="#242a29" stroke-width="0.12" stroke-linecap="round">',
    ]
    if imported:
        attribution = " ".join(
            imported[key] for key in ("attribution", "license", "source", "usage") if imported.get(key)
        )
        out.insert(3, f"<metadata>{escape(attribution)}</metadata>")
    for glyph in document["glyphs"]:
        for stroke in glyph["strokes"]:
            c = np.asarray(stroke["cubics"], dtype=float) / 10
            start = " ".join(f"{x:.5f}" for x in c[0, 0])
            rest = " ".join(
                "C " + " ".join(f"{x:.5f}" for x in row[1:].ravel()) for row in c
            )
            out.append(
                f'<path data-character-index="{glyph["index"]}" data-order="{stroke["order"]}" d="M {start} {rest}"/>'
            )
    return ("\n".join([*out, "</g>", "</svg>", ""])).encode()


def image_stream(image):
    if image.mode == "L":
        attrs = (f"/Type /XObject /Subtype /Image /Width {image.width} /Height {image.height}"
                 " /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode")
        return stream(compress(image.tobytes()), attrs)
    raw = BytesIO()
    image.save(raw, format="JPEG", quality=96, subsampling=0)
    data = raw.getvalue()
    attrs = f"/Type /XObject /Subtype /Image /Width {image.width} /Height {image.height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode"
    return stream(data, attrs)


def stream(data, attrs=""):
    return (
        f"<< {attrs} /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"
    )


def pdf(images, width_mm, height_mm):
    """Embed rendered pages at exact millimetre dimensions in a PDF 1.4 file."""
    out = BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = {}

    def add(i, data):
        offsets[i] = out.tell()
        out.write(f"{i} 0 obj\n".encode() + data + b"\nendobj\n")

    w, h = (f"{val * 72 / 25.4:.6f}" for val in (width_mm, height_mm))
    kids = []
    add(1, b"<< /Type /Catalog /Pages 2 0 R >>")
    for i, image in enumerate(images):
        page = 3 + i * 3
        kids.append(f"{page} 0 R")
        add(
            page,
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Contents {page + 1} 0 R /Resources << /XObject << /InkPage {page + 2} 0 R >> >> >>".encode(),
        )
        add(page + 1, stream(f"q {w} 0 0 {h} 0 0 cm /InkPage Do Q".encode()))
        add(page + 2, image_stream(image))
    add(2, f"<< /Type /Pages /Count {len(kids)} /Kids [{' '.join(kids)}] >>".encode())
    xref = out.tell()
    out.write(f"xref\n0 {len(offsets) + 1}\n0000000000 65535 f \n".encode())
    for i in range(1, len(offsets) + 1):
        out.write(f"{offsets[i]:010} 00000 n \n".encode())
    out.write(
        f"trailer\n<< /Size {len(offsets) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return out.getvalue()
