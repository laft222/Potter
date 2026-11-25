"""Fixed-frame comparison of visible ink and ordered-stroke proxies."""

import numpy as np
from scipy.spatial import cKDTree

from ..phase31.metrics import sample
from .model import component_groups, design, samples


def mean_distance(a, b):
    return float((cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()) * 0.5)


def affine_summary(x, y):
    fit = np.linalg.lstsq(design(x).reshape(-1, 3), y.reshape(-1, 2), rcond=None)[0]
    linear = fit[1:].T / 54.5
    return np.array(
        [
            np.degrees(
                np.arctan2(linear[1, 0] - linear[0, 1], linear[0, 0] + linear[1, 1])
            ),
            np.degrees(
                np.arctan2(
                    (linear.T @ linear)[0, 1],
                    max(
                        np.linalg.norm(linear[:, 0]) * np.linalg.norm(linear[:, 1]),
                        1e-8,
                    ),
                )
            ),
        ]
    ), y - design(x) @ fit


def slant(points):
    centered = points - points.mean(0)
    cov = centered.T @ centered
    return float(np.degrees(0.5 * np.arctan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1])))


def aspect(points):
    w, h = np.maximum(np.ptp(points, axis=0), 0.1)
    return float(np.log(w / h))


def angle(x):
    d = np.diff(x, axis=1)
    return np.arctan2(d[..., 1], d[..., 0])


def angular_distance(delta):
    return np.abs(np.arctan2(np.sin(delta), np.cos(delta)))


def evaluate(glyph, canonical, teacher, predictions, ink):
    dense = np.concatenate(sample(predictions, spacing=0.7))
    slant_error = abs((slant(dense) - slant(ink) + 90) % 180 - 90)
    out = {
        "ink_chamfer": mean_distance(dense, ink),
        "ink_aspect_error": abs(aspect(dense) - aspect(ink)),
        "ink_axis_error_deg": slant_error,
    }
    if len(predictions) != len(teacher):
        return out
    x, t, p = map(samples, (canonical, teacher, predictions))
    ac, local_p = affine_summary(x, p)
    at, local_t = affine_summary(x, t)
    angle_p, angle_t = angle(p), angle(t)
    d1, d2 = (p - x).ravel(), (t - x).ravel()
    denominator = float(np.linalg.norm(d1) * np.linalg.norm(d2))
    groups = {}
    for i, group in enumerate(component_groups(glyph)):
        if group:
            groups.setdefault(group[0][0], []).append(i)
    component = (
        [
            np.linalg.norm(
                (p[idx].mean((0, 1)) - p.mean((0, 1)))
                - (t[idx].mean((0, 1)) - t.mean((0, 1)))
            )
            for idx in groups.values()
        ]
        if len(groups) > 1
        else []
    )
    return out | {
        "rotation_error_deg": float(abs((ac[0] - at[0] + 180) % 360 - 180)),
        "shear_error_deg": float(abs(ac[1] - at[1])),
        "rotation_signed_deg": float(ac[0]),
        "shear_signed_deg": float(ac[1]),
        "teacher_rotation_deg": float(at[0]),
        "teacher_shear_deg": float(at[1]),
        "tangent_error_deg": float(
            np.degrees(angular_distance(angle_p - angle_t).mean())
        ),
        "curvature_error_deg": float(
            np.degrees(angular_distance(np.diff(angle_p) - np.diff(angle_t)).mean())
        ),
        "start_error": float(np.linalg.norm(p[:, 0] - t[:, 0], axis=1).mean()),
        "end_error": float(np.linalg.norm(p[:, -1] - t[:, -1], axis=1).mean()),
        "component_error": float(np.mean(component)) if component else None,
        "local_error": float(np.linalg.norm(local_p - local_t, axis=-1).mean()),
        "displacement_cosine": float(d1 @ d2 / denominator)
        if denominator > 1e-8
        else None,
        "displacement_gain": float(np.linalg.norm(d1) / max(np.linalg.norm(d2), 1e-6)),
    }
