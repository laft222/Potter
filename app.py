"""Vercel ASGI entry point for Plotter Studio."""

import os
from pathlib import Path

# The handwriting engine is CPU-bound and mostly operates on small arrays.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from plotter.studio.hosted import create_app

app = create_app(Path(__file__).resolve().parent)
