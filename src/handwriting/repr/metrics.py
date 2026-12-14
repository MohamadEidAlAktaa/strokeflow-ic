"""Width-independent geometry and neutral, shared-frame render metrics."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from ..schema import stroke_slices
from .r1_arclength import geometry, resample_polyline


def chamfer_distance(reference, reconstruction, step=0.01):
    """Average the two mean nearest-point distances, in x-height units."""
    a, b = [resample_polyline(s, step)[0][:, :2] for s in (reference, reconstruction)]
    if not len(a) or not len(b):
        if len(a) == len(b):
            return 0.0
        raise ValueError("Chamfer distance requires ink in both inputs")
    return float(0.5 * (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()))


def _render(points, size, origin, scale):
    image = Image.new("L", size)
    draw = ImageDraw.Draw(image)
    pixels = np.rint((points[:, :2] - origin) * [scale, -scale]).astype(int) + 1
    for span in stroke_slices(points[:, 2]):
        path = list(map(tuple, pixels[span].tolist()))
        if len(path) == 1:
            draw.point(path[0], fill=1)
        else:
            draw.line(path, fill=1, width=1)
    return np.asarray(image, dtype=bool)


def raster_metrics(reference, reconstruction, pixels_per_unit=32):
    """One-pixel binary ink on the union bounding box with one pixel of padding."""
    if pixels_per_unit <= 0:
        raise ValueError("pixels_per_unit must be positive")
    a, b = geometry(reference), geometry(reconstruction)
    xy = np.concatenate([a, b])[:, :2]
    if not len(xy):
        return dict(iou=1.0, l1=0.0)
    origin = [xy[:, 0].min(), xy[:, 1].max()]
    size = tuple((np.ceil(np.ptp(xy, axis=0) * pixels_per_unit).astype(int) + 3).tolist())
    left, right = [_render(p, size, origin, pixels_per_unit) for p in (a, b)]
    union = np.count_nonzero(left | right)
    return dict(iou=float(np.count_nonzero(left & right) / union), l1=float(np.mean(left != right)))


def reconstruction_metrics(reference, reconstruction, step=0.01, pixels_per_unit=32):
    return dict(
        chamfer=chamfer_distance(reference, reconstruction, step),
        **raster_metrics(reference, reconstruction, pixels_per_unit),
    )


def geometric_moments(sample):
    """Slant in degrees from vertical, width/height, lifts/point, ink/stroke and slope.

    Weight slant by vertical travel and fold reversed strokes onto the same
    axis. Estimate the baseline from the lower decile in each horizontal bin.
    Unobservable moments (e.g. slant of a dot) are zero.
    """
    points = geometry(sample)
    xy = points[:, :2]
    lifts = int(points[:, 2].sum())
    delta = np.diff(xy, axis=0)[points[:-1, 2] == 0]
    dx, dy = delta.T
    weight = np.abs(dy)
    slant = 0.0
    if weight.sum():
        angles = np.arctan2(dx * np.sign(dy), weight)
        slant = np.rad2deg(np.average(angles, weights=weight))

    slope = 0.0
    width, height = np.ptp(xy, axis=0) if len(xy) else (0.0, 0.0)
    if width > 1e-8:
        bins = np.linspace(xy[:, 0].min(), xy[:, 0].max(), 13)
        groups = np.searchsorted(bins[1:-1], xy[:, 0])
        base = np.array(
            [
                (np.mean(xy[groups == i, 0]), np.percentile(xy[groups == i, 1], 10))
                for i in np.unique(groups)
            ]
        )
        x, y = (base - base.mean(axis=0)).T
        if (x * x).sum() > 1e-12:
            slope = (x * y).sum() / (x * x).sum()
    return dict(
        mean_slant_angle=float(slant),
        aspect_ratio=float(width / height) if height > 1e-8 else 0.0,
        pen_lift_ratio=lifts / max(1, len(points)),
        mean_stroke_length=float(np.linalg.norm(delta, axis=1).sum() / max(1, lifts)),
        baseline_slope=float(slope),
    )


MOMENTS = ("mean_slant_angle", "aspect_ratio", "pen_lift_ratio", "baseline_slope")


def moment_vector(sample):
    # Count lifts at the same arc-length spacing across pen devices,
    # skeletons and generated samples, independent of their sampling rate.
    values = geometric_moments(resample_polyline(sample)[0])
    return np.array([values[k] for k in MOMENTS])
