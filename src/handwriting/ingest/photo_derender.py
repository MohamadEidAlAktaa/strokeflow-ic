"""Offline ink to centerline trajectories with an optional learned backend."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

from ._lines import assemble_lines, median_rgb, summarize
from .appearance import AppearanceProfile


def _thinning_tables():
    # Zhang-Suen neighbours ordered clockwise from north. Two directional
    # passes remove simple border points while preserving endpoints.
    p = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
    n, e, s, w = p[:, ::2].T
    transitions = (~p & np.roll(p, -1, axis=1)).sum(1)
    simple = (transitions == 1) & (p.sum(1) >= 2) & (p.sum(1) <= 6)
    return (simple & ~(n & e & s) & ~(e & s & w), simple & ~(n & e & w) & ~(n & s & w))


_TABLES = _thinning_tables()
_KERNEL = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], np.uint8)


def _thin(mask):
    ink = mask.astype(np.uint8)
    while True:
        changed = False
        for table in _TABLES:
            code = ndi.correlate(ink, _KERNEL, mode="constant")
            remove = table[code] & (ink != 0)
            if remove.any():
                ink[remove] = 0
                changed = True
        if not changed:
            return ink


def _trace(skeleton):
    """Walk every undirected edge once, continuing straight through crossings."""
    nodes = set(zip(*np.nonzero(skeleton)))
    edges = {}
    for y, x in nodes:
        # Suppress diagonal shortcuts around a connected orthogonal corner.
        edges[y, x] = {
            (y + i, x + j)
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            if (i or j)
            and (y + i, x + j) in nodes
            and not (i and j and ((y + i, x) in nodes or (y, x + j) in nodes))
        }
    for start in sorted(nodes, key=lambda a: (len(edges[a]), a)):
        if not edges[start] and not any(
            (start[0] + i, start[1] + j) in nodes for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j
        ):
            yield [start]
        while edges[start]:
            path = [start]
            current = start
            while edges[current]:
                options = edges[current]
                if len(options) == 1 or len(path) == 1:
                    nxt = min(options)
                else:
                    dy, dx = np.subtract(current, path[-5] if len(path) >= 5 else path[0])

                    def tangent(node):
                        y, x = node[0] - current[0], node[1] - current[1]
                        return (dy * y + dx * x) / np.hypot(y, x), node

                    nxt = max(options, key=tangent)
                options.remove(nxt)
                edges[nxt].remove(current)
                path.append(nxt)
                current = nxt
            yield path


def skeleton_strokes(mask):
    """Recover local radii by distance transform before thinning."""
    labels, count = ndi.label(mask, np.ones((3, 3)))
    for label, box in enumerate(ndi.find_objects(labels, count), 1):
        component = np.pad(labels[box] == label, 1)
        distance = ndi.distance_transform_edt(component)
        skeleton = _thin(component)
        if not skeleton.any():
            skeleton[np.unravel_index(np.argmax(distance), distance.shape)] = 1
        for path in _trace(skeleton):
            y, x = np.array(path, dtype=float).T
            width = np.maximum(0.5, distance[y.astype(int), x.astype(int)] - 0.35)
            if len(x) >= 5:
                # Suppress 1-px integer staircasing while keeping endpoints pinned.
                xs = ndi.gaussian_filter1d(x, sigma=2.0, mode="nearest")
                ys = ndi.gaussian_filter1d(y, sigma=2.0, mode="nearest")
                xs[0], xs[-1] = x[0], x[-1]
                ys[0], ys[-1] = y[0], y[-1]
                x, y = xs, ys
            yield np.column_stack([x + box[1].start - 1, y + box[0].start - 1, width])


def _rgb(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return _rgb(ImageOps.exif_transpose(opened))
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    return np.asarray(image.convert("RGB"))


def _binarize(rgb):
    gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32)
    size = max(31, min(gray.shape) // 12 | 1)
    paper = ndi.uniform_filter(gray, size)
    contrast = paper - gray
    noise = np.median(np.abs(contrast))
    mask = contrast > max(9, 5 * noise)
    # Reject specks, keeping small genuine dots.
    labels, _ = ndi.label(mask, np.ones((3, 3)))
    keep = np.bincount(labels.ravel()) >= 3
    keep[0] = False
    return keep[labels]


class SkeletonTrajectoryDerenderer:
    def derender(self, image, *, name=None, page=None):
        """Accept a path, PIL image or uint8 array. Return lines and median profile."""
        if name is None:
            name = Path(image).stem if isinstance(image, (str, Path)) else "image"
        rgb = _rgb(image)
        mask = _binarize(rgb)
        background = median_rgb(rgb[~mask])
        if not mask.any():
            return [], AppearanceProfile(bg_rgb=background)
        ink = median_rgb(rgb[mask])
        strokes = list(skeleton_strokes(mask))
        lines = assemble_lines(strokes, [ink] * len(strokes), background, name, "photo", page)
        return lines, summarize(lines)


class InkSightDerenderer:
    """Adapter for a checkpoint-specific predictor returning raw XY polylines.

    Supply a callable that runs the InkSight preprocessing, model and token
    decoder on an RGB array. Use the image for appearance only.
    """

    def __init__(self, predictor=None):
        if predictor is None:
            raise ImportError(
                "Install TensorFlow, download the InkSight checkpoint and pass "
                "its decoded trajectory predictor to InkSightDerenderer(predictor)."
            )
        self.predictor = predictor

    def derender(self, image, *, name=None, page=None):
        rgb = _rgb(image)
        mask = _binarize(rgb)
        background = median_rgb(rgb[~mask])
        if not mask.any():
            return [], AppearanceProfile(bg_rgb=background)
        ink = median_rgb(rgb[mask])
        distance = ndi.distance_transform_edt(mask)
        strokes = []
        for path in self.predictor(rgb):
            xy = np.asarray(path, dtype=float)
            if len(xy):
                radii = ndi.map_coordinates(distance, xy.T[::-1], order=1)
                strokes.append(np.column_stack([xy, np.maximum(0.5, radii)]))
        lines = assemble_lines(
            strokes, [ink] * len(strokes), background, name or "image", "inksight", page
        )
        return lines, summarize(lines)
