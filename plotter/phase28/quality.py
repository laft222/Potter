"""Ink support checks usable without the graph-learning dependencies."""

import numpy as np
from scipy.spatial.distance import cdist

from ..phase25.common import cloud


def paths_of(row, field="image_curves"):
    return [np.asarray(p) for p in row[field]]


def acceptable(row):
    truth = np.asarray(row["ink_skeleton"])
    paths = paths_of(row, "curves")
    points = cloud(paths, 20)
    distance = cdist(points, truth)
    precision = float((distance.min(1) < 5.0).mean())
    recall = float((distance.min(0) < 5.0).mean())
    stroke_support = (distance.min(1).reshape(len(paths), 20) < 5.5).mean(1)
    return (
        precision >= 0.66
        and recall >= 0.56
        and np.quantile(stroke_support, 0.15) >= 0.44
    )
