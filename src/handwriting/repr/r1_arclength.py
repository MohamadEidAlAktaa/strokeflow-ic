"""Uniform pen-down arc-length sampling and flow-matching lift channels."""

import numpy as np

from ..schema import CanonicalStrokeSample, stroke_slices


def geometry(data):
    """Accept canonical samples, canonical point arrays or decoded polylines."""
    if isinstance(data, CanonicalStrokeSample):
        return data.geometry.astype(float)
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] not in (3, 4) or not np.isfinite(data).all():
        raise ValueError("expected finite (N, 3) or (N, 4) points")
    return data[:, [0, 1, -1]]


def resample_polyline(data, step=0.05):
    """Return [x, y, lift] and nearest original indices. Include both endpoints."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be positive")
    points = geometry(data)
    chunks, indices = [], []
    for span in stroke_slices(points[:, 2]):
        xy = points[span, :2]
        arc = np.r_[0.0, np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
        # Equal subdivisions avoid a tiny final step. A dot remains one point.
        n = int(np.ceil(arc[-1] / step)) + 1
        u = np.linspace(0, arc[-1], n)
        samples = np.zeros((n, 3))
        for axis in range(2):
            samples[:, axis] = np.interp(u, arc, xy[:, axis])
        samples[-1, 2] = 1
        chunks.append(samples)
        nearest = np.searchsorted((arc[:-1] + arc[1:]) * 0.5, u)
        nearest[-1] = len(arc) - 1
        indices.append(span.start + nearest)
    if not chunks:
        return np.empty((0, 3)), np.empty(0, dtype=int)
    return np.concatenate(chunks), np.concatenate(indices)


def encode_r1(sample, step=0.05):
    """Return deltas (including initial offset and pen-up jumps) and optional labels."""
    seq, nearest = resample_polyline(sample, step)
    seq[:, :2] = np.diff(seq[:, :2], axis=0, prepend=np.zeros((1, 2)))
    ids = getattr(sample, "char_ids", None)
    return seq.astype(np.float32), None if ids is None else ids[nearest]


def decode_r1(seq):
    points = np.array(seq, dtype=float, copy=True)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("expected finite (N, 3) deltas")
    points[:, :2] = points[:, :2].cumsum(axis=0)
    return points


def dequantize_lifts(lifts, delta=0.3, rng=None):
    if not 0 <= delta < 1:
        raise ValueError("delta must be in [0, 1)")
    lifts = np.asarray(lifts, dtype=np.float32)
    if not np.isin(lifts, (0, 1)).all():
        raise ValueError("expected binary lifts")
    noise = np.random.default_rng(rng).uniform(-delta, delta, lifts.shape)
    return (2 * lifts - 1 + noise).astype(np.float32)


def quantize_lifts(values):
    return (np.asarray(values) > 0).astype(np.float32)
