"""Map an observed paper plane in camera pixels to machine XY millimetres."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

SOURCES = {"bed-structure": "固定ベッド構造", "measured-plane": "絶対位置を測った紙面基準"}
SCHEMA = "potter-camera-plane/1"


def points(values, count=None):
    xy = np.asarray(values, dtype=float)
    if xy.ndim != 2 or xy.shape[1:] != (2,) or not np.isfinite(xy).all():
        raise ValueError("有限のXY点を指定してください。")
    if (count is not None and len(xy) != count) or len(xy) > 150:
        raise ValueError("基準点の件数が不正です。")
    return xy


def transform(matrix, xy):
    xy = np.asarray(xy, dtype=float)
    homogeneous = np.c_[xy, np.ones(len(xy))] @ np.asarray(matrix).T
    if np.any(abs(homogeneous[:, 2]) < 1e-8):
        raise ValueError("校正の座標変換が有効範囲を外れました。")
    return homogeneous[:, :2] / homogeneous[:, 2:]


def normalize(xy):
    center = xy.mean(0)
    scale = np.sqrt(2) / max(np.linalg.norm(xy - center, axis=1).mean(), 1e-10)
    matrix = np.array([[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1]])
    return transform(matrix, xy), matrix


def homography(pixel, machine):
    a, n = normalize(pixel)
    b, m = normalize(machine)
    x, y = a.T
    u, v = b.T
    one, zero = np.ones(len(a)), np.zeros(len(a))
    system = np.vstack((np.c_[x, y, one, zero, zero, zero, -x*u, -y*u, -u],
                        np.c_[zero, zero, zero, x, y, one, -x*v, -y*v, -v]))
    if np.linalg.matrix_rank(system) < 8:
        raise ValueError("基準点が一直線上にあるか、点の分布が不十分です。")
    _, _, vectors = np.linalg.svd(system)
    return np.linalg.inv(m) @ vectors[-1].reshape(3, 3) @ n


def lens_correct(xy, size, coefficients):
    if not any(coefficients):
        return xy
    center = np.asarray(size) / 2
    observed = (xy - center) / max(size)
    estimate = observed.copy()
    k1, k2 = coefficients
    for _ in range(12):
        r2 = np.sum(estimate**2, axis=1)
        factor = 1 + k1*r2 + k2*r2**2
        if np.any(factor < 0.5):
            raise ValueError("レンズ補正係数が範囲外です。")
        estimate = observed / factor[:, None]
    return estimate * max(size) + center


@dataclass(frozen=True)
class Calibration:
    size: tuple
    pose: tuple
    plane_z: float
    source: str
    fixture_only: bool
    pixel: list
    machine: list
    holdout_px: list
    holdout_mm: list
    radial: tuple
    matrix: list
    fit_rmse_mm: float
    holdout_rmse_mm: float
    holdout_max_mm: float

    def export(self):
        raw = asdict(self)
        raw.pop("matrix")
        return {"schema": SCHEMA, **raw}

    def xy(self, pixels):
        return transform(self.matrix, lens_correct(np.asarray(pixels), self.size, self.radial))

    def pixels(self, xy):
        ideal = transform(np.linalg.inv(self.matrix), xy)
        center = np.asarray(self.size) / 2
        normalized = (ideal - center) / max(self.size)
        r2 = np.sum(normalized**2, axis=1)
        k1, k2 = self.radial
        return normalized * (1 + k1*r2 + k2*r2**2)[:, None] * max(self.size) + center


def fit(raw):
    if not isinstance(raw, dict) or raw.get("schema", SCHEMA) != SCHEMA or raw.get("source") not in SOURCES:
        raise ValueError("ベッド固定部または絶対位置が既知の紙面基準を選んでください。")
    size, pose = raw.get("size"), raw.get("pose")
    if not isinstance(size, (list, tuple)) or len(size) != 2 or any(type(v) is not int or not 80 <= v <= 4096 for v in size):
        raise ValueError("校正画像の解像度を確認してください。")
    xyz = np.asarray(pose, dtype=float)
    radial = np.asarray(raw.get("radial", (0, 0)), dtype=float)
    z = float(raw["plane_z"])
    if (xyz.shape != (3,) or not np.isfinite(xyz).all() or np.any(abs(xyz) > 300)
            or not np.isfinite(z) or not -3 <= z <= 30 or radial.shape != (2,)
            or not np.isfinite(radial).all() or np.any(abs(radial) > 0.5) or xyz[2] <= z):
        raise ValueError("撮影時の共通XYZ・用紙面高さ・レンズ補正を確認してください。")
    a = points(raw["pixel"])
    b = points(raw["machine"], len(a))
    x = points(raw["holdout_px"])
    y = points(raw["holdout_mm"], len(x))
    if len(a) < 4 or len(x) < 2 or np.any(np.linalg.norm(x[:, None] - a, axis=2) < 1):
        raise ValueError("校正点4点以上と、校正に使わない検査点2点以上が必要です。")
    if any(np.any((p < 0) | (p >= size)) for p in (a, x)) or np.any(np.ptp(a, axis=0) < np.asarray(size) * 0.15):
        raise ValueError("紙面全体を覆う基準点を選んでください。")
    try:
        if ConvexHull(a).volume < 0.035 * size[0] * size[1]:
            raise ValueError("校正点が狭い範囲に偏っています。")
    except QhullError as exc:
        raise ValueError("校正点を紙面に分散してください。") from exc
    ac, xc = [lens_correct(p, size, radial) for p in (a, x)]
    h = homography(ac, b)
    if np.linalg.cond(h) > 1e8:
        raise ValueError("校正の数値条件が不安定です。")
    error = np.linalg.norm(transform(h, ac) - b, axis=1)
    validation = np.linalg.norm(transform(h, xc) - y, axis=1)
    return Calibration(tuple(size), tuple(xyz.tolist()), z, raw["source"], raw.get("fixture_only") is True, a.tolist(), b.tolist(),
                       x.tolist(), y.tolist(), tuple(radial.tolist()), h.tolist(),
                       float(np.sqrt(np.mean(error**2))), float(np.sqrt(np.mean(validation**2))), float(validation.max()))


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def polygon_area(vertices):
    return abs(cross(vertices, np.roll(vertices, -1, axis=0)).sum()) / 2


def find_paper(image):
    """Find an isolated bright quadrilateral; withhold candidates that touch the frame."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    gray = rgb.mean(2)
    threshold = max(105.0, (float(np.percentile(gray, 40)) + float(np.percentile(gray, 95))) / 2)
    mask = ndimage.binary_closing(gray >= threshold, iterations=2)
    labels, count = ndimage.label(mask)
    if count == 0:
        raise ValueError("明るい用紙候補を検出できません。")
    areas = np.bincount(labels.ravel())
    candidates = []
    for item in np.argsort(areas[1:])[-5:][::-1] + 1:
        area = areas[item]
        if not 0.018 <= area / mask.size <= 0.78:
            continue
        part = labels == item
        if any(edge.any() for edge in (part[:3], part[-3:], part[:, :3], part[:, -3:])):
            continue
        edge = part & ~ndimage.binary_erosion(part)
        xy = np.stack(np.nonzero(edge)[::-1], axis=1)
        try:
            hull = xy[ConvexHull(xy).vertices].astype(float)
        except QhullError:
            continue
        vertices = hull.copy()
        while len(vertices) > 4:
            left = vertices - np.roll(vertices, 1, axis=0)
            right = np.roll(vertices, -1, axis=0) - vertices
            vertices = np.delete(vertices, np.argmin(abs(cross(left, right))), axis=0)
        hull_area, area4 = polygon_area(hull), polygon_area(vertices)
        if min(np.linalg.norm(vertices - np.roll(vertices, -1, axis=0), axis=1)) < 25:
            continue
        fill, corner_fit = min(1, area / max(hull_area, 1)), area4 / max(hull_area, 1)
        inside = ndimage.binary_erosion(part, iterations=5)
        outside = ndimage.binary_dilation(part, iterations=7) & ~part
        contrast = float(np.median(gray[inside]) - np.median(gray[outside])) if inside.any() and outside.any() else 0
        score = min(fill, corner_fit, np.clip((contrast + 15)/105, 0, 1))
        if score >= 0.80 and fill >= 0.90 and corner_fit >= 0.95:
            vertices = np.roll(vertices, -int(np.argmin(vertices.sum(1))), axis=0)
            candidates.append((float(score), vertices, area))
    if not candidates:
        raise ValueError("用紙の四辺を確認できません。照明、遮蔽、画面端を確認してください。")
    candidates.sort(key=lambda row: row[0], reverse=True)
    if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.10:
        raise ValueError("用紙に見える候補が複数あります。余分な白い物を取り除いてください。")
    score, vertices, _ = candidates[0]
    return vertices, score


def recognize(image, calibration=None, *, pose=None, plane_z=None, bed_bounds=(0, 0, 180, 180)):
    quad, score = find_paper(image)
    result = {"corners_px": quad.tolist(), "confidence": score, "machine": None, "grid_px": []}
    if calibration is None:
        return result | {"reason": "絶対校正がありません。"}
    if tuple(image.size) != calibration.size or pose is None or plane_z is None or (
        np.max(np.abs(np.asarray(pose) - calibration.pose)) > 0.15
        or abs(float(plane_z) - calibration.plane_z) > 0.12
    ):
        return result | {"reason": "解像度・撮影XYZまたは用紙面高さが校正と一致しません。"}
    if calibration.holdout_max_mm > 2.0 or calibration.fit_rmse_mm > 1.5:
        return result | {"reason": "独立検査点または校正点の誤差が大きすぎます。"}
    p = calibration.xy(quad)
    edge = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(edge, axis=1)
    width, height = (lengths[[0, 2]].mean(), lengths[[1, 3]].mean())
    cos = np.sum(edge * np.roll(edge, -1, axis=0), axis=1) / np.maximum(lengths * np.roll(lengths, -1), 1e-8)
    if (min(width, height) < 8 or max(width, height) > 300 or np.max(abs(cos)) > .18
            or max(abs(lengths[0]-lengths[2])/width, abs(lengths[1]-lengths[3])/height) > .12):
        return result | {"reason": "機械座標上で用紙の長方形を確認できません。"}
    heading = float(np.degrees(np.arctan2(edge[0, 1], edge[0, 0])))
    lo, hi = np.asarray(bed_bounds[:2]), np.asarray(bed_bounds[2:])
    paper_pose = {"corners_mm": p.tolist(), "origin_mm": p[0].tolist(),
                  "width_mm": float(width), "height_mm": float(height), "angle_deg": heading}
    margin = 3.0
    # A polygon in machine coordinates, clipped to the nominal bed rectangle.
    u, v = edge[0] / lengths[0], -edge[3] / lengths[3]
    region = [p[0]+margin*(u+v), p[1]+margin*(-u+v), p[2]-margin*(u+v), p[3]+margin*(u-v)]
    region = clip_polygon(region, lo, hi)
    grid = []
    for n in range(0, 181, 20):
        for segment in (([n, 0], [n, 180]), ([0, n], [180, n])):
            grid.append([xy.tolist() for xy in calibration.pixels(segment)])
    return result | {"machine": paper_pose | {"nominal_paper_region_mm": [v.tolist() for v in region],
                     "pen_reach_verified": False}, "grid_px": grid, "reason": None}


def clip_polygon(vertices, lo, hi):
    for axis, bound, sign in ((0, lo[0], 1), (1, lo[1], 1), (0, hi[0], -1), (1, hi[1], -1)):
        if not vertices:
            break
        result = []
        for a, b in zip(vertices, vertices[1:] + vertices[:1], strict=True):
            ain, bin_ = sign*(a[axis]-bound) >= 0, sign*(b[axis]-bound) >= 0
            if ain != bin_:
                result.append(a + (b - a) * (bound - a[axis]) / (b[axis] - a[axis]))
            if bin_:
                result.append(b)
        vertices = result
    return vertices
