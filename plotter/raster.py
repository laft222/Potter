"""Rasterization of continuous ink envelopes and mask metrics."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates

from .geometry import CELL, WIDTH_KNOTS, evaluate, sample_times


def image_points(mask):
    return (np.argwhere(mask)[:, ::-1] + .5) * CELL / mask.shape[0]


def distance_field(mask):
    return distance_transform_edt(mask, sampling=CELL / mask.shape[0])


def at_points(field, points):
    pixels = points[:, ::-1] * field.shape[0] / CELL - .5
    return map_coordinates(field, pixels.T, order=1, mode="constant", cval=0)


def rasterize(curves, radii, resolution, antialias=1):
    size = resolution * antialias
    image = Image.new("L", (size, size))
    draw = ImageDraw.Draw(image)
    factor = size / CELL
    for curve, profile in zip(curves, radii):
        t = sample_times(curve, .95 / antialias)
        points = evaluate(curve, t) * factor
        radius = np.interp(t, WIDTH_KNOTS, profile) * factor
        tangent = np.gradient(points, axis=0)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        offset = normal * radius[:, None]
        # Cells are filled independently to handle loops and corners without SVG fill rules.
        positive = points + offset
        negative = points - offset
        for i in range(len(points) - 1):
            draw.polygon([tuple(positive[i]), tuple(positive[i+1]),
                          tuple(negative[i+1]), tuple(negative[i])], fill=255)
        for (x, y), r in zip(points, radius):
            draw.ellipse((x-r, y-r, x+r, y+r), fill=255)
    if antialias > 1:
        image = image.resize((resolution, resolution), Image.Resampling.LANCZOS)
    return image


def binary_render(curves, radii, resolution):
    return np.asarray(rasterize(curves, radii, resolution, antialias=2)) >= 128


def iou(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 1.0


def outline(mask):
    return mask & ~binary_erosion(mask)


class MaskTarget:
    def __init__(self, mask):
        self.mask = mask
        self.resolution = mask.shape[0]
        self.edge = outline(mask)
        self.edge_distances = distance_field(~self.edge)
        self.inside = distance_field(mask)

    def compare(self, predicted):
        other = outline(predicted)
        if not np.any(other):
            return {"iou": iou(self.mask, predicted), "outline_chamfer": None,
                    "outline_hd95": None, "outline_hausdorff": None}
        forward = self.edge_distances[other]
        backward = distance_field(~other)[self.edge]
        return {
            "iou": iou(self.mask, predicted),
            "outline_chamfer": float((forward.mean() + backward.mean()) / 2),
            "outline_hd95": float(max(np.quantile(forward, .95), np.quantile(backward, .95))),
            "outline_hausdorff": float(max(forward.max(), backward.max())),
        }
