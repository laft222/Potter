"""Compare against visible ink in a shared frame, with skeleton as a second proxy."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from ..geometry import evaluate, sample_times
from ..raster import iou


def apply(points, matrix):
    return np.asarray(points) @ matrix[:2, :2].T + matrix[:2, 2]


def affine(scale, offset):
    result = np.eye(3)
    result[:2, :2] = np.diag(scale)
    result[:2, 2] = offset
    return result


def sample(paths, spacing=0.7):
    return [evaluate(p, sample_times(p, spacing)) for p in paths]


def points(mask):
    return np.argwhere(mask)[:, ::-1] + 0.5


def cloud(paths):
    return np.concatenate(paths) if paths else np.empty((0, 2))


def shape(p):
    if not len(p):
        return {
            "log_aspect": None,
            "axis_deg": None,
            "centroid_x": None,
            "centroid_y": None,
        }
    span = np.maximum(np.ptp(p, axis=0), 0.5)
    center = p.mean(0)
    if len(p) >= 2:
        cov = (p - center).T @ (p - center)
        # Axis modulo 180 degrees, at undefined orientation for near-isotropic support.
        spread = np.hypot(cov[0, 0] - cov[1, 1], 2 * cov[0, 1])
        angle = (
            float(np.degrees(0.5 * np.arctan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1])))
            if spread > np.trace(cov) * 0.03
            else None
        )
    else:
        angle = None
    return {
        "log_aspect": float(np.log(span[0] / span[1])),
        "axis_deg": angle,
        "centroid_x": float(center[0]),
        "centroid_y": float(center[1]),
    }


def mask_scores(a, target):
    size = max(1, int(target.sum()))
    return {
        "iou": iou(a, target),
        "missing": float((target & ~a).sum() / size),
        "extra": float((a & ~target).sum() / size),
    }


class Target:
    def __init__(self, raw, clean, skeleton, gray):
        self.raw, self.clean, self.skeleton, self.gray = raw, clean, skeleton, gray
        self.ink_points = points(raw)
        self.bones = points(skeleton)
        self.factor = 100 / max(raw.shape)
        distance = distance_transform_edt(clean)
        self.radius = float(
            np.clip(
                np.median(distance[skeleton]) if skeleton.any() else 1,
                1,
                max(2, max(raw.shape) * 0.085),
            )
        )
        self.ink_tree = cKDTree(self.ink_points)
        self.bone_tree = cKDTree(self.bones)
        self.ink_shape = shape(self.ink_points)

    def tube(self, strokes):
        canvas = Image.new("1", self.raw.shape[::-1])
        draw = ImageDraw.Draw(canvas)
        width = max(1, round(2 * self.radius - 1))
        for stroke in strokes:
            xy = [tuple(p - 0.5) for p in stroke]
            if len(xy) >= 2:
                draw.line(xy, fill=1, width=width, joint="curve")
            for x, y in (xy[0], xy[-1]):
                radius = max(0, (width - 1) / 2)
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=1)
        return np.asarray(canvas)

    def score(self, strokes, *, full=True):
        q = cloud(strokes)
        result = {
            "points": len(q),
            "outside_raw": None,
            "outside_clean": None,
            "mean_original_darkness": None,
            "skeleton_chamfer_100": None,
            "ink_distance_100": None,
            "uncovered_skeleton": None,
            **shape(q),
        }
        if len(q):
            indices = np.floor(q).astype(int)
            x, y = indices.T
            valid = (
                (x >= 0) & (x < self.raw.shape[1]) & (y >= 0) & (y < self.raw.shape[0])
            )
            raw, clean, darkness = (np.zeros(len(q)) for _ in range(3))
            xy = (y[valid], x[valid])
            raw[valid], clean[valid] = self.raw[xy], self.clean[xy]
            darkness[valid] = 1 - self.gray[xy] / 255
            result.update(
                {
                    "outside_raw": float(1 - raw.mean()),
                    "outside_clean": float(1 - clean.mean()),
                    "mean_original_darkness": float(darkness.mean()),
                    "ink_distance_100": float(
                        self.ink_tree.query(q)[0].mean() * self.factor
                    )
                    if len(self.ink_points)
                    else None,
                }
            )
            if len(self.bones):
                to_ink = self.bone_tree.query(q)[0]
                result["skeleton_forward_100"] = float(to_ink.mean() * self.factor)
                if full:
                    reverse = cKDTree(q).query(self.bones)[0]
                    result["skeleton_chamfer_100"] = float(
                        (to_ink.mean() + reverse.mean()) * 0.5 * self.factor
                    )
                    result["uncovered_skeleton"] = float((reverse > self.radius).mean())
        if full:
            mask = self.tube(strokes)
            result.update(
                {
                    "ink_" + key: value
                    for key, value in mask_scores(mask, self.raw).items()
                }
            )
            result.update(
                {
                    "clean_" + key: value
                    for key, value in mask_scores(mask, self.clean).items()
                }
            )
        return result


def difference(a, b):
    if not len(a) or not len(b):
        return None
    return float((cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()) / 2)
