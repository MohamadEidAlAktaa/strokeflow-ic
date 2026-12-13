"""PyMuPDF vector extraction, offset ribbon recovery and PDF test fixtures."""

from pathlib import Path

import numpy as np
import pymupdf as fitz
from scipy.spatial import cKDTree

from ..schema import stroke_slices
from ._lines import assemble_lines, summarize
from .photo_derender import skeleton_strokes


def _paths(drawing):
    """Split discontinuous subpaths, preserving original polygon vertices."""
    path = []
    for op, *args in drawing["items"]:
        if op in ("qu", "re"):
            if path:
                yield np.array(path)
                path = []
            q = args[0]
            yield np.array([q.ul, q.ur, q.lr, q.ll, q.ul], dtype=float)
            continue
        if op not in ("l", "c"):
            continue
        control = np.array(args, dtype=float)
        if path and not np.allclose(path[-1], control[0], rtol=0, atol=1e-5):
            yield np.array(path)
            path = []
        if not path:
            path.append(control[0])
        if op == "c":
            length = np.linalg.norm(np.diff(control, axis=0), axis=1).sum()
            t = np.linspace(0, 1, int(np.clip(np.ceil(length), 8, 4096)) + 1)[1:, None, None]
            curve = control[None]
            for _ in range(3):
                curve = (1 - t) * curve[:, :-1] + t * curve[:, 1:]
            path.extend(curve[:, 0])
        else:
            path.append(control[-1])
    if path:
        if drawing["closePath"]:
            path.append(path[0])
        yield np.array(path)


def _self_intersects(p):
    """Sweep segment bounding boxes along the widest coordinate."""
    q = np.roll(p, -1, axis=0)
    lo, hi = np.minimum(p, q), np.maximum(p, q)
    axis = np.ptp(p, axis=0).argmax()
    other = 1 - axis

    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    active = []
    for i in np.argsort(lo[:, axis]):
        active = [j for j in active if hi[j, axis] >= lo[i, axis]]
        for j in active:
            if (
                abs(i - j) in (1, len(p) - 1)
                or lo[i, other] > hi[j, other]
                or hi[i, other] < lo[j, other]
            ):
                continue
            if (
                side(p[i], q[i], p[j]) * side(p[i], q[i], q[j]) <= 0
                and side(p[j], q[j], p[i]) * side(p[j], q[j], q[i]) <= 0
            ):
                return True
        active.append(i)
    return False


def _arc_sample(side, n):
    arc = np.r_[0, np.linalg.norm(np.diff(side, axis=0), axis=1).cumsum()]
    u = np.linspace(0, arc[-1], n)
    return np.column_stack([np.interp(u, arc, c) for c in side.T])


def _pair_boundary(p):
    """Find end caps, then compare exact offset pairs and equal-arc pairs.

    An offset exporter often emits one vertex per centerline sample on
    both sides. Independent simplification destroys this correspondence.
    Prefer the pairing whose cross sections stay short and normal to ink.
    """
    n = len(p)
    edges = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(edges, axis=1)
    unit = edges / lengths[:, None]
    turns = 1 - (unit * np.roll(unit, 1, axis=0)).sum(1)
    cap = turns + np.roll(turns, -1)
    arc = lengths.cumsum() - lengths / 2
    perimeter = lengths.sum()
    axis = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][0]
    along = (p + edges / 2) @ axis
    candidates = {tuple(sorted((int(along.argmin()), int(along.argmax()))))}
    # Include opposing sharp caps on strongly curved ribbons where PCA
    # extrema lie on the same side. Also check the PDF subpath seam.
    for i in [n - 1, *np.argsort(-cap)[:10]]:
        separation = np.abs(arc - arc[i]) / perimeter
        j = np.argmax(cap - 12 * np.abs(separation - 0.5))
        candidates.add(tuple(sorted((i, j))))
        if n % 2 == 0:
            candidates.add(tuple(sorted((i, (i + n // 2) % n))))
    best, result = np.inf, None
    for i, j in sorted(candidates):
        if min(j - i, n - j + i) < 2:
            continue
        a, b = p[i + 1 : j + 1], np.concatenate([p[: i + 1][::-1], p[j + 1 :][::-1]])
        count = max(len(a), len(b))
        pairs = [(_arc_sample(a, count), _arc_sample(b, count))]
        if len(a) == len(b):
            pairs.insert(0, (a, b))
        for left, right in pairs:
            center = (left + right) * 0.5
            cross = left - right
            width = np.linalg.norm(cross, axis=1)
            tangent = np.gradient(center, axis=0)
            norm = np.linalg.norm(tangent, axis=1)
            length = np.linalg.norm(np.diff(center, axis=0), axis=1).sum()
            if length < 2 * width.mean() or width.min() <= 0:
                continue
            skew = np.abs((cross * tangent).sum(1)) / np.maximum(norm * width, 1e-10)
            score = skew.mean() + width.max() / length + 0.1 * width.std() / width.mean()
            if score < best and skew.mean() < 0.55 and width.max() < 5 * width.mean():
                best, result = score, np.column_stack([center, width * 0.5])
                # A seam at the end cap means the first exported side runs
                # opposite to our traversal. Preserve its original direction.
                if j == n - 1:
                    result = result[::-1]
    return result


def _raster_outline(p, even_odd):
    # Let MuPDF apply the PDF winding rule, including at crossings.
    extent = np.ptp(p, axis=0)
    scale = min(8, 1024 / max(extent.max(), 1))
    origin = p.min(0) - 3 / scale
    with fitz.open() as doc:
        page = doc.new_page(width=extent[0] * scale + 6, height=extent[1] * scale + 6)
        shape = page.new_shape()
        shape.draw_polyline(((p - origin) * scale).tolist())
        shape.finish(color=None, fill=(0, 0, 0), closePath=True, even_odd=even_odd)
        shape.commit()
        pix = page.get_pixmap(colorspace=fitz.csGRAY)
        mask = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128
    traces = list(skeleton_strokes(mask))
    for stroke in traces:
        stroke[:, :2] = (stroke[:, :2] + 0.5) / scale + origin
        stroke[:, 2] /= scale
    # A self-crossing offset ribbon may still tell us *when* each branch
    # was drawn. Sample the raster skeleton in that order only when the
    # putative pairs cover it in both directions to within a nib diameter.
    if traces and len(p) % 2 == 0:
        guide = _pair_boundary(p)
        if guide is not None and len(guide) * 2 == len(p):
            skeleton = np.concatenate(traces)
            distance, nearest = cKDTree(skeleton[:, :2]).query(guide[:, :2])
            coverage = cKDTree(guide[:, :2]).query(skeleton[:, :2])[0]
            if (distance <= 2 * guide[:, 2]).all() and coverage.max() <= 2 * np.median(guide[:, 2]):
                yield np.column_stack([skeleton[nearest, :2], guide[:, 2]])
                return

    # Avoid overweighting rasterized ink in mixed vector lines.
    spacing = np.median(np.linalg.norm(np.diff(p, axis=0), axis=1))
    for stroke in traces:
        arc = np.r_[0, np.linalg.norm(np.diff(stroke[:, :2], axis=0), axis=1).cumsum()]
        step = min(spacing, np.median(stroke[:, 2]) * 1.5)
        if len(stroke) > 2 and arc[-1] < step * (len(stroke) - 1):
            u = np.linspace(0, arc[-1], int(np.ceil(arc[-1] / step)) + 1)
            stroke = np.column_stack([np.interp(u, arc, c) for c in stroke.T])
        yield stroke


def _recover(p, even_odd):
    if np.linalg.norm(p[0] - p[-1]) < 1e-5:
        p = p[:-1]
    if len(p) < 3:
        return
    extent = np.ptp(p, axis=0)
    if extent.min() <= 1e-6:
        return
    if not _self_intersects(p):
        area = abs(p[:, 0] @ np.roll(p[:, 1], 1) - p[:, 1] @ np.roll(p[:, 0], 1)) / 2
        perimeter = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).sum()
        if 4 * np.pi * area / perimeter**2 > 0.83:
            yield np.array([[*p.mean(0), np.sqrt(area / np.pi)]])
            return
        if len(p) == 4 and extent.max() < 2 * extent.min() and area > 0.8 * extent.prod():
            return  # solid rectangular decoration
        paired = _pair_boundary(p)
        if paired is not None:
            yield paired
            return
    yield from _raster_outline(p, even_odd)


def _rgb(color):
    return tuple(int(round(255 * c)) for c in color)


def _extract_page(page, name):
    strokes, colors = [], []
    background = (255, 255, 255)
    for drawing in page.get_drawings():
        filled = drawing["fill"] is not None and drawing["fill_opacity"] > 0
        if not filled and not drawing["stroke_opacity"]:
            continue
        color = _rgb(drawing["fill"] if filled else drawing["color"])
        if (
            filled
            and drawing["rect"].get_area() >= 0.95 * page.rect.get_area()
            and len(drawing["items"]) == 1
            and drawing["items"][0][0] == "re"
        ):
            background = color
            continue
        for p in _paths(drawing):
            p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]]
            if filled:
                recovered = list(_recover(p, drawing["even_odd"]))
            else:
                radius = (drawing["width"] or 1) / 2
                recovered = [np.column_stack([p, np.full(len(p), radius)])]
            strokes.extend(recovered)
            colors.extend([color] * len(recovered))
    return assemble_lines(strokes, colors, background, name, "pdf", page.number)


def extract_pdf_strokes(pdf_path, page_indices=None):
    """Extract vector lines in requested zero-based page order and a median profile."""
    lines = []
    with fitz.open(pdf_path) as pdf:
        for i in range(len(pdf)) if page_indices is None else page_indices:
            lines.extend(_extract_page(pdf[i], Path(pdf_path).stem))
    return lines, summarize(lines)


def create_synthetic_stylus_pdf(sample, out_path, mode="stroked"):
    """Write actual PDF paths at 72 points per unit, with no embedded trajectory data.

    Positive canonical widths are radii. Zero indicates unknown width.
    PDF strokes have constant width per path, filled offsets retain pressure.
    """
    if mode not in ("stroked", "filled_polygon"):
        raise ValueError("expected stroked or filled_polygon")
    points = sample.points.astype(float)
    xy = points[:, :2] * [72, -72]
    radius = 72 * np.where(points[:, 2] > 0, points[:, 2], 0.0225)
    margin = 12 + radius.max(initial=0)
    xy += margin - xy.min(0, initial=0)
    with fitz.open() as doc:
        page = doc.new_page(
            width=xy[:, 0].max(initial=0) + margin, height=xy[:, 1].max(initial=0) + margin
        )
        for span in stroke_slices(points[:, 3]):
            path, r = xy[span], radius[span]
            if len(path) == 1:
                page.draw_circle(path[0].tolist(), float(r[0]), color=None, fill=(0, 0, 0))
            elif mode == "stroked":
                page.draw_polyline(
                    path.tolist(),
                    width=float(2 * np.median(r)),
                    closePath=False,
                    lineCap=1,
                    lineJoin=1,
                )
            else:
                d = np.gradient(path, axis=0)
                normal = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(
                    np.linalg.norm(d, axis=1, keepdims=True), 1e-9
                )
                offset = normal * r[:, None]
                polygon = np.vstack([path + offset, (path - offset)[::-1]])
                page.draw_polyline(polygon.tolist(), color=None, fill=(0, 0, 0), closePath=True)
        doc.save(out_path)
