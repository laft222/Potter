from base64 import b64decode
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from ..data import atomic_bytes


def comparison(output, case):
    def decode(value):
        return Image.open(BytesIO(b64decode(value.split(",", 1)[1]))).convert("RGB")

    def tile(key, image, lines, label):
        column, row = key % 4, key // 4
        scale = min(232 / image.width, 183 / image.height)
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.BILINEAR,
        )
        x = column * 250 + (250 - image.width) // 2
        y = row * 234 + 39
        frame.paste(image, (x, y))
        draw.text((column * 250 + 8, row * 234 + 13), label, font=font, fill="#16322d")
        w, h = case["size"]
        for path in lines:
            coords = [
                (x + a * image.width / w, y + b * image.height / h) for a, b in path
            ]
            if len(coords) > 1:
                draw.line(coords, fill="#ce283b", width=2)
            elif coords:
                a, b = coords[0]
                draw.ellipse((a - 2, b - 2, a + 2, b + 2), fill="#ce283b")

    frame = Image.new("RGB", (1000, 702), "#f5f8f6")
    draw = ImageDraw.Draw(frame)
    font = ImageFont.load_default(size=14)
    gray = case["layers"]["aligned"]
    tile(0, decode(case["layers"]["native"]), [], f"Source  {case['id']}")
    tile(1, decode(gray), case["branches"], "Native skeleton")
    tile(
        2, decode(gray), [[p] for p in case["normalized_skeleton"]], "Normalized first"
    )
    tile(
        3,
        decode(gray),
        [case["branches"][i - 1] for i in case["removed"]],
        "Pruned branches",
    )
    for i, method in enumerate("ABCDE"):
        if method in case["methods"]:
            entry = case["methods"][method]
            tile(
                i + 4,
                decode(gray),
                entry["lines"],
                f"{method}  ink IoU {entry['scores']['ink_iou']:.3f}",
            )
    tile(
        9, decode(case["methods"]["D"]["difference"]), [], "D  missing blue / extra red"
    )
    data = BytesIO()
    frame.save(data, format="PNG")
    atomic_bytes(output / "examples" / f"{case['id']}.png", data.getvalue())
