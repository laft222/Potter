"""Use SDT's writer encoder as a few-shot prior, leaving its decoder unused."""

import numpy as np
from PIL import Image

from ..phase23.sdt import CHECKPOINT_SHA, SDT


def image_patch(image, box):
    crop = image.crop(tuple(box)).convert("L")
    crop.thumbnail((56, 56), Image.Resampling.LANCZOS)
    result = Image.new("L", (64, 64), 255)
    result.paste(crop, ((64 - crop.width) // 2, (64 - crop.height) // 2))
    return np.asarray(result, dtype=np.float32) / 255.0


class SDTWriter:
    def __init__(self, source, weights):
        self.runner = SDT(source, weights)

    def extract(self, images, samples):
        model, torch = self.runner.model, self.runner.torch
        pixels = torch.tensor(
            np.stack([image_patch(images[r["page"]], r["box"]) for r in samples])
        )[:, None]
        with torch.inference_mode():
            features = model.Feat_Encoder(pixels)
            features = features.reshape(len(samples), 512, -1).permute(2, 0, 1)
            encoded = model.base_encoder(model.add_position(features))
            writer_memory = model.writer_head(encoded)
            signature = writer_memory.mean((0, 1))
            return torch.nn.functional.normalize(signature, dim=0).numpy()

    @property
    def checkpoint(self):
        return CHECKPOINT_SHA
