"""Generate comparison figures, a full kana chart, and ready-to-inspect letters."""
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from ..data import digest, write_json
from ..export import write_png
from ..phase12.curves import new_quality_issues, quality_signature
from ..stroke_metrics import compare_curves
from ..stroke_visuals import stroke_tile, typography
from .letter import (
    DEFAULT_STRENGTH,
    compose,
    export_letter,
    glyph_curves,
    read_model,
    varied_curves,
)
from .render import paint

BACKGROUND = "#eef2f3"
TITLE = "#203544"
SECONDARY = "#456272"
METHOD_LABELS = {"reference": "基準線", "direct": "直接推定", "individual": "個人別RBF",
                 "shared": "共有モデル", "hybrid": "補正案", "chosen": "採用線"}
EXAMPLES = {
    "thanks": "いつもおちからぞえをいただき\nありがとうございます\nこころよりおれいもうしあげます",
    "business": "このたびはミーティングのおじかんをいただき\nまことにありがとうございます\nひきつづきどうぞよろしくおねがいいたします",
    "note": "あたたかいメッセージを\nありがとうございました\nまたおあいできるひをたのしみにしています",
}
STRENGTHS = (0., DEFAULT_STRENGTH, .9, 1.5)


def add_title(draw, title, subtitle):
    draw.text((23, 12), title, font=typography(27, True), fill=TITLE)
    draw.text((24, 53), subtitle, font=typography(14), fill=SECONDARY)


def comparisons(path, model, outlines, chars):
    labels = ("元の字形", *METHOD_LABELS.values())
    width, step, tile = 943, 116, 102
    image = Image.new("RGB", (width, 94 + 115*len(chars) + 12), BACKGROUND)
    draw = ImageDraw.Draw(image)
    title = model["writer_provenance"].get("name", model["writer"])
    add_title(draw, f"{title} の仮名ストローク", "元フォントと各方式。中心線の色は筆画ごとに同じ順序で表示。")
    for i, label in enumerate(labels):
        draw.text((100 + i*step, 74), label, font=typography(13, True), fill=TITLE)
    for row, char in enumerate(chars):
        y = 99 + 115*row
        draw.text((23, y+9), char, font=typography(26, True), fill=TITLE)
        record = model["characters"][char]
        draw.text((11, y+52), METHOD_LABELS[record["method"]], font=typography(12), fill=SECONDARY)
        source_image = outlines / f"U+{ord(char):04X}.png"
        if source_image.exists():
            with Image.open(source_image) as saved:
                image.paste(saved.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (100, y))
        for i, method in enumerate(METHOD_LABELS, 1):
            if method == "chosen" or method in record["curves"]:
                image.paste(stroke_tile(glyph_curves(model, char, method)[0], tile), (100+i*step, y))
    write_png(path, image, {"reference": model["source"], "writer": model["writer_provenance"]})


def font_samples(path, models, glyphs, seed):
    text = "いつもおせわになっております\nまことにありがとうございます"
    width, step = 1080, 145
    image = Image.new("RGB", (width, 89 + step*len(models)), BACKGROUND)
    draw = ImageDraw.Draw(image)
    add_title(draw, "手紙向けの書体比較", "同じ文章を各書体から中心線にして、同じ線幅で表示。")
    for row, model in enumerate(models):
        y = 88 + step*row
        document, curves = compose(text, glyphs, model, "", seed, 0, 0., 24)
        size = document["coordinate_system"]["size"]
        draw.text((22, y+12), model["writer_provenance"]["name"], font=typography(15, True), fill=TITLE)
        panel = paint(curves, size, output_scale=.47)
        image.paste(panel, (209, y))
    write_png(path, image, {"reference": models[0]["source"], "text": text})


def atlas(path, model):
    chars = list(model["characters"])
    side, columns = 94, 14
    rows = (len(chars)+columns-1)//columns
    image = Image.new("RGB", (36+side*columns, 88+(side+15)*rows), BACKGROUND)
    draw = ImageDraw.Draw(image)
    add_title(draw, f"仮名 {len(chars)} 字の中心軌跡", "各枠に生成ストロークと Unicode を表示。黄土色の点は学習・基準線による補完。")
    for k, char in enumerate(chars):
        x = 18+(k % columns)*side
        y = 83+(k // columns)*(side+15)
        curves, method = glyph_curves(model, char)
        tile = paint(curves, (109, 109), output_scale=.68)
        image.paste(tile, (x+5, y))
        draw.text((x+9, y+76), char, font=typography(15, True), fill=TITLE)
        draw.text((x+32, y+80), f"{ord(char):04X}", font=typography(11), fill=SECONDARY)
        if method not in {"direct", "hybrid"}:
            draw.ellipse((x+79, y+81, x+83, y+85), fill="#bd6a21")
    write_png(path, image, {"source": model["source"], "writer": model["writer_provenance"]})


def variant_sheet(path, model, glyphs, seed):
    characters = "ありがとうすずトド"
    rows, tile, left, step = 5, 92, 110, 98
    image = Image.new("RGB", (left+step*len(characters)+8, 86 + rows*step), BACKGROUND)
    draw = ImageDraw.Draw(image)
    add_title(draw, "同じ仮名の書き分け", f"標準形と4変種。変動強度 {DEFAULT_STRENGTH:.2f}。")
    for y in range(rows):
        draw.text((22, 104+y*step), "標準形" if y == 0 else f"変種 {y}", font=typography(16, True), fill=TITLE)
        for x, char in enumerate(characters):
            base, _ = glyph_curves(model, char)
            curves, _ = varied_curves(glyphs[char], base, model["variation"], seed, y, DEFAULT_STRENGTH, x)
            image.paste(stroke_tile(curves, tile), (left+x*step, 88+y*step))
    write_png(path, image, {"source": model["source"], "seed": seed})


def stacked_examples(path, model, glyphs, model_hash, seed, *, ink=False):
    count = 2 if ink else len(STRENGTHS)
    image = Image.new("RGB", (1195, 85 + count*143), BACKGROUND)
    draw = ImageDraw.Draw(image)
    legend = ("中心線と配置は同一。プレビューの線幅だけを変更。" if ink else
              "同じ乱数を使い、字形と配置の変動強度を比較。")
    add_title(draw, "一定幅と可変幅" if ink else "変動強度による比較", legend)
    row_options = [(DEFAULT_STRENGTH, kind) for kind in ("uniform", "tapered")] if ink else [
        (strength, "uniform") for strength in STRENGTHS]
    for row, (strength, kind) in enumerate(row_options):
        document, curves = compose("ありがとうございます ありがとうございます", glyphs, model,
                                   model_hash, seed, 1, strength, 60)
        width, height = document["coordinate_system"]["size"]
        panel = paint(curves, (width, height), kind, min(1., 1025/width))
        panel.thumbnail((1025, 129), Image.Resampling.LANCZOS)
        label = ("一定幅" if kind=="uniform" else "可変幅") if ink else f"{strength:.2f}"
        draw.text((25, 131+row*143), label, font=typography(17, True), fill=TITLE)
        image.paste(panel, (141, 87+row*143))
    write_png(path, image, {"source": model["source"], "seed": seed})


def variation_audit(path, model, glyphs, seed):
    def examine(char, number, strength, guard):
        base, _ = glyph_curves(model, char)
        curves, amount = varied_curves(glyphs[char], base, model["variation"], seed,
                                      number, strength, ord(char), guard=guard)
        problems = new_quality_issues(quality_signature(base), quality_signature(curves))
        displacement = compare_curves(curves, base)[0]["arc_mean_distance"]
        return {"new_structure_flags": sum(problems.values()), "distance": displacement,
                "accepted_strength_factor": amount}

    rows = {}
    for strength in STRENGTHS[1:]:
        guarded = [examine(char, v, strength, True) for char in model["characters"] for v in (1, 2, 3)]
        row = {"count": len(guarded), "flagged": sum(a["new_structure_flags"] > 0 for a in guarded),
               "changed": sum(a["distance"] > 1e-6 for a in guarded),
               "mean_distance": float(np.mean([a["distance"] for a in guarded])),
               "factors": dict(Counter(a["accepted_strength_factor"] for a in guarded))}
        if strength == DEFAULT_STRENGTH:
            unchecked = [examine(char, v, strength, False) for char in model["characters"] for v in (1, 2, 3)]
            row["flagged_without_guard"] = sum(a["new_structure_flags"] > 0 for a in unchecked)
        rows[str(strength)] = row
    write_json(path, {"source": model["variation"]["source"], "seed": seed, "strengths": rows})


def showcase(output, model_path, glyphs, seed):
    model = read_model(model_path)
    model_hash = digest(model_path)
    for name, text in EXAMPLES.items():
        export_letter(model_path, glyphs, text, output / name, seed=seed, variants=4,
                      strength=DEFAULT_STRENGTH, columns=24, ink="uniform", method="chosen")
    export_letter(model_path, glyphs, EXAMPLES["thanks"], output / "ink-tapered", seed=seed, variants=2,
                  strength=DEFAULT_STRENGTH, columns=24, ink="tapered", method="chosen")
    atlas(output / "all-kana.png", model)
    variant_sheet(output / "variants.png", model, glyphs, seed)
    stacked_examples(output / "strengths.png", model, glyphs, model_hash, seed)
    stacked_examples(output / "ink-comparison.png", model, glyphs, model_hash, seed, ink=True)
    variation_audit(output / "variation-audit.json", model, glyphs, seed)
