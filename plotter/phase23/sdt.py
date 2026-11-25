"""Run the upstream Japanese SDT checkpoint without changing its learned network."""

import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..data import digest
from ..geometry import arc_samples

COMMIT = "ba1da572c5c9947a192672e7de639987b878603f"
CHECKPOINT_SHA = "4fef4015aed86566f95576b32210531e7ebc748aa03f6cb5c165088ffdd2fe81"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def condition_image(curves):
    """Crop the support trajectory and render a black-on-white 64px writer sample."""
    lines = [arc_samples(c, 80) for c in curves]
    points = np.concatenate(lines)
    center = (points.min(0) + points.max(0)) / 2
    scale = 56 / max(np.ptp(points, axis=0).max(), 1)
    image = Image.new("L", (64, 64), 255)
    draw = ImageDraw.Draw(image)
    for line in lines:
        draw.line([tuple(p) for p in (line - center) * scale + 31.5], fill=0, width=2)
    return np.array(image, dtype=np.float32) / 255


def neutral_image(character, font_file=FONT):
    """Standard printed content, independent of the writer and held-out target."""
    font = ImageFont.truetype(font_file, 56)
    mask = Image.new("L", (100, 100), 255)
    draw = ImageDraw.Draw(mask)
    draw.text((50, 50), character, font=font, fill=0, anchor="mm")
    box = Image.eval(mask, lambda v: 255 - v).getbbox()
    if not box:
        raise ValueError(f"No neutral image for {character}")
    crop = mask.crop(box)
    crop.thumbnail((57, 57), Image.Resampling.LANCZOS)
    image = Image.new("L", (64, 64), 255)
    image.paste(crop, ((64 - crop.width) // 2, (64 - crop.height) // 2))
    return np.array(image, dtype=np.float32) / 255


class SDT:
    def __init__(self, source, weights, threads=2):
        import torch
        import torchvision.models

        before = perf_counter()
        weights = Path(weights).resolve()
        if digest(weights) != CHECKPOINT_SHA:
            raise ValueError(
                "Japanese SDT checkpoint digest differs from the pinned file"
            )
        sys.path.insert(0, str(Path(source).resolve()))
        try:
            from models import model as upstream
        finally:
            sys.path.pop(0)
        self.torch = torch
        self.upstream = upstream
        torch.set_num_threads(threads)
        resnet = torchvision.models.resnet18
        # Checkpoint restores both ResNets in full. The constructors need no ImageNet download.
        with patch.object(
            torchvision.models, "resnet18", lambda **kw: resnet(weights=None)
        ):
            self.model = upstream.SDT_Generator().cpu()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.load_seconds = perf_counter() - before

    def select(self, logits):
        """Upstream top mixture mean and pen argmax with device-safe indexing."""
        torch = self.torch
        components = logits[:, 3:23].argmax(1, keepdim=True)
        x = logits[:, 23:43].gather(1, components)
        y = logits[:, 43:63].gather(1, components)
        pen = torch.nn.functional.one_hot(logits[:, :3].argmax(1), 3).to(logits)
        return torch.cat((x, y, pen), dim=1)

    def _inputs(self, support, chars, font_file):
        torch = self.torch
        images = torch.tensor(np.stack(support))
        target = torch.tensor(np.stack([neutral_image(c, font_file) for c in chars]))[
            :, None
        ]
        return images[None, :, None].repeat(len(chars), 1, 1, 1, 1), target

    def generate(self, support, chars, font_file=FONT, max_len=150):
        """Equivalent causal decoder using only prefix positions visible at each step."""
        torch = self.torch
        model = self.model
        samples, content = self._inputs(support, chars, font_file)
        batch = len(chars)
        with torch.inference_mode():
            features = model.Feat_Encoder(samples.view(-1, 1, 64, 64))
            features = features.reshape(batch * len(support), 512, -1).permute(2, 0, 1)
            memory = model.base_encoder(model.add_position(features))
            writer = self.upstream.rearrange(
                model.writer_head(memory), "t (b n) c -> (t n) b c", b=batch
            )
            glyph = self.upstream.rearrange(
                model.glyph_head(memory), "t (b n) c -> (t n) b c", b=batch
            )
            src = model.content_encoder(content).mean(0)[None]
            mask = self.upstream.generate_square_subsequent_mask(max_len)
            results = [[] for _ in chars]
            done = np.zeros(batch, dtype=bool)
            for step in range(max_len):
                src[-1] = model.add_position(src[-1], step=step)
                writer_h = model.wri_decoder(
                    src, writer, tgt_mask=mask[: step + 1, : step + 1]
                )
                glyph_h = model.gly_decoder(
                    writer_h[-1], glyph, tgt_mask=mask[: step + 1, : step + 1]
                )
                tokens = self.select(model.EmbtoSeq(glyph_h[-1][-1]))
                for j, token in enumerate(tokens.tolist()):
                    if not done[j]:
                        results[j].append(token)
                        done[j] = token[4] == 1
                if done.all():
                    break
                src = torch.cat((src, model.SeqtoEmb(tokens)[None]))
        return results

    def upstream_cpu(self, support, chars, font_file=FONT, max_len=150):
        """Run the unaltered upstream decoder with its CUDA-only selector replaced."""
        inputs = self._inputs(support, chars, font_file)
        with (
            self.torch.inference_mode(),
            patch.object(self.upstream, "get_seq_from_gmm", self.select),
        ):
            return self.model.inference(*inputs, max_len).numpy()
