"""Stroke-local smoothing and image-space checks for derendered words."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.signal import savgol_filter

from ..eval.amr import _otsu_threshold
from ..ingest.photo_derender import _rgb, _thin, _trace
from ..repr.r1_arclength import geometry
from ..schema import stroke_slices


def smooth_savgol_strokes(points: np.ndarray, *, window: int = 5, polyorder: int = 2) -> np.ndarray:
    """Smooth each pen-down path independently, keeping endpoints and metadata exact."""
    xy_pen = geometry(points)
    result = np.array(points, copy=True)
    for span in stroke_slices(xy_pen[:, 2]):
        xy = xy_pen[span, :2]
        if len(xy) >= window:
            smooth = savgol_filter(xy, window, polyorder, axis=0)
            result[span.start + 1 : span.stop - 1, :2] = smooth[1:-1]
    return result


def _arc_length(xy):
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def _fraction_near(source, target, radius):
    # The EDT has no target pixel to measure against for an empty mask.
    if not source.any() or not target.any():
        return 0.0
    distances = ndi.distance_transform_edt(~target)
    return float(np.mean(distances[source] <= radius))


def check_derender_quality(
    ref_image,
    points_px: np.ndarray,
    text: str,
    *,
    trocr_cer: float | None = None,
    cer_max: float = 0.15,
    min_coverage: float = 0.85,
    min_precision: float = 0.85,
    length_ratio_bounds: tuple[float, float] = (0.8, 1.4),
    max_strokes_per_char: float = 2.5,
    radius_px: float = 2.0,
) -> dict:
    """Score y-down pixel trajectories against reference ink, reporting all failed gates."""
    gray = np.asarray(Image.fromarray(_rgb(ref_image)).convert("L"))
    ink = gray < _otsu_threshold(gray)
    skeleton = _thin(ink).astype(bool)

    points = geometry(points_px)
    spans = list(stroke_slices(points[:, 2]))
    canvas = Image.new("L", gray.shape[::-1])
    draw = ImageDraw.Draw(canvas)
    stroke_length = 0.0
    for span in spans:
        xy = points[span, :2]
        stroke_length += _arc_length(xy)
        coords = list(map(tuple, np.rint(xy).astype(int)))
        if len(coords) == 1:
            draw.point(coords[0], fill=1)
        else:
            draw.line(coords, fill=1, width=1)

    generated = np.asarray(canvas, dtype=bool)
    coverage = _fraction_near(skeleton, generated, radius_px)
    precision = _fraction_near(generated, ndi.binary_dilation(ink), radius_px)
    skeleton_length = sum(_arc_length(path) for path in _trace(skeleton))
    length_ratio = stroke_length / max(skeleton_length, 1e-6)
    strokes_per_char = len(spans) / max(1, len(text.replace(" ", "")))

    low, high = length_ratio_bounds
    checks = {
        "trocr_cer": trocr_cer is None or trocr_cer < cer_max,
        "coverage": coverage >= min_coverage,
        "precision": precision >= min_precision,
        "length_ratio": low <= length_ratio <= high,
        "strokes_per_char": strokes_per_char <= max_strokes_per_char,
    }
    reasons = [name for name, passed in checks.items() if not passed]
    return dict(
        passed=not reasons,
        coverage=coverage,
        precision=precision,
        length_ratio=length_ratio,
        num_strokes=len(spans),
        strokes_per_char=strokes_per_char,
        trocr_cer=trocr_cer,
        reasons=reasons,
    )
