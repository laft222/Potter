"""Identifiers shared by the simulator file writer and independent reader."""

import hashlib
import json

HEADER = "; POTTER PHASE 6.0 | SIMULATION ONLY | NO EXECUTABLE COMMANDS"


def profile_sha(cfg):
    data = json.dumps(cfg.data(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()
