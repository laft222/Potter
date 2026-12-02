"""Read and verify the frozen Phase 2.9 model and the files it references."""

from ..data import digest
from ..phase2.data import read_pack


def load_model(root):
    model = read_pack(root / "model.json.gz")
    if any(digest(root / f) != checksum for f, checksum in model["sha256"].items()):
        raise ValueError("The fitted sources changed, run phase29 train")
    return model
