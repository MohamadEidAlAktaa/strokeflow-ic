"""Absolute, ramp-subtracted geometry. Only the encoders integrate legacy deltas."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .r1_arclength import encode_r1
from .r2_bezier import _evaluate, encode_r2_with_chars

GEOM_DIMS = {"r1_abs": 2, "r2_abs": 6}


@dataclass
class ChannelStats:
    representation: str
    w_bar: float
    mean: np.ndarray
    std: np.ndarray

    def __post_init__(self):
        dim = GEOM_DIMS.get(self.representation)
        self.w_bar = float(self.w_bar)
        self.mean = np.asarray(self.mean, np.float32)
        self.std = np.asarray(self.std, np.float32)
        if (
            not np.isfinite(self.w_bar)
            or self.w_bar < 0
            or any(a.shape != (dim,) or not np.isfinite(a).all() for a in (self.mean, self.std))
            or (self.std <= 1e-4).any()
        ):
            raise ValueError("invalid absolute coordinate statistics")

    def save(self, path):
        data = dict(
            representation=self.representation,
            w_bar=self.w_bar,
            mean=self.mean.tolist(),
            std=self.std.tolist(),
        )
        Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def assert_normalized(self, z_geom, valid_mask):
        """Accept a token mask or a per-channel mask excluding move handles."""
        z = np.asarray(z_geom)
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape == z.shape[:-1]:
            mask = mask[..., None]
        mask = np.broadcast_to(mask, z.shape)
        for i in range(len(self.mean)):
            values = z[..., i][mask[..., i]]
            assert values.size, f"no valid observations for channel {i}"
            mean, std = values.mean(dtype=float), values.std(dtype=float)
            assert abs(mean) < 0.08 and abs(std - 1) < 0.15, (i, mean, std)

    def normalize(self, geom, pen):
        z = (geom - self.mean) / self.std
        if self.representation == "r2_abs":
            z[pen > 0.5, 2:] = 0
        return np.column_stack((z, pen)).astype(np.float32, copy=False)


def ramp(n, num_chars, w_bar):
    return np.linspace(0, max(1, num_chars) * w_bar, n)


def chord_coords(d, handles):
    """Project two handle offsets onto d and its perpendicular, divided by |d|²."""
    dx, dy = d.T[:, :, None]
    hx, hy = handles.transpose(2, 0, 1)
    length_sq = np.maximum(dx**2 + dy**2, 1e-8)
    return np.stack(((hx * dx + hy * dy) / length_sq, (hy * dx - hx * dy) / length_sq), -1)


def handle_offsets(d, coords):
    dx, dy = d.T[:, :, None]
    u, v = coords.transpose(2, 0, 1)
    return np.stack((u * dx - v * dy, u * dy + v * dx), -1)


def raw_geometry(sample, representation, w_bar, *, step=0.10, eps=0.02, corner_angle=50):
    """Unstandardized residuals, binary pen flags and transcript indices."""
    if representation == "r1_abs":
        tokens, ids = encode_r1(sample, step)
        if ids is None:
            ids = np.full(len(tokens), -1, np.int32)
    elif representation == "r2_abs":
        tokens, ids = encode_r2_with_chars(sample, eps, corner_angle)
    else:
        raise ValueError("unknown absolute representation")
    n = len(tokens)
    pen = tokens[:, -1].copy()
    d = tokens[:, :2].astype(float)
    xy = d.cumsum(0)
    xy[:, 0] -= ramp(n, len(sample.text), w_bar)
    if representation == "r2_abs":
        theta = tokens[:, 4].astype(float)
        tangent = np.column_stack((np.cos(theta), np.sin(theta)))
        h1 = np.roll(tangent, 1, axis=0) * tokens[:, 2:3]
        h2 = -tangent * tokens[:, 3:4]
        shape = chord_coords(d, np.stack((h1, h2), 1)).clip(-2.5, 2.5)
        shape[pen > 0.5] = 0
        xy = np.column_stack((xy, shape.reshape(n, 4)))
    return xy.astype(np.float32), pen, ids


def _encode(sample, stats, representation, **options):
    if stats.representation != representation:
        raise ValueError("wrong representation for statistics")
    geom, pen, ids = raw_geometry(sample, representation, stats.w_bar, **options)
    return stats.normalize(geom, pen), ids


def encode_r1_abs(sample, stats, step=0.10):
    return _encode(sample, stats, "r1_abs", step=step)


def encode_r2_abs(sample, stats, eps=0.02, corner_angle=50):
    return _encode(sample, stats, "r2_abs", eps=eps, corner_angle=corner_angle)


def _restore(seq, num_chars, stats, representation):
    x = np.asarray(seq, dtype=float)
    if (
        stats.representation != representation
        or x.ndim != 2
        or x.shape[1] != len(stats.mean) + 1
        or not np.isfinite(x).all()
    ):
        raise ValueError("invalid absolute tokens or statistics")
    geom = x[:, :-1] * stats.std + stats.mean
    geom[:, 0] += ramp(len(x), num_chars, stats.w_bar)
    return geom, x[:, -1] > 0.5


def decode_r1_abs(seq_norm, num_chars, stats):
    xy, lift = _restore(seq_norm, num_chars, stats, "r1_abs")
    if len(lift):
        lift[-1] = True
    return np.column_stack((xy, lift))


def decode_r2_abs(seq_norm, num_chars, stats, samples_per_seg=8):
    """Each move starts a stroke. Consecutive moves preserve isolated dots."""
    if not isinstance(samples_per_seg, (int, np.integer)) or samples_per_seg < 1:
        raise ValueError("expected positive integer samples_per_seg")
    geom, move = _restore(seq_norm, num_chars, stats, "r2_abs")
    if not len(move):
        return np.empty((0, 3))
    move[0] = True
    ends = geom[:, :2]
    d = np.diff(ends, axis=0, prepend=ends[:1])
    draw = ~move & (np.linalg.norm(d, axis=1) >= 1e-6)
    p3 = ends[draw]
    p0 = ends[np.flatnonzero(draw) - 1]
    h1, h2 = handle_offsets(d[draw], geom[draw, 2:].reshape(-1, 2, 2)).transpose(1, 0, 2)
    controls = np.stack((p0, p0 + h1, p3 + h2, p3))[:, :, None]
    t = np.linspace(0, 1, samples_per_seg + 1)[1:, None]
    # Scatter endpoints and interior samples in token order.
    points = np.zeros((len(move), samples_per_seg, 3))
    points[:, -1, :2] = ends
    points[draw, :, :2] = _evaluate(controls, t)
    points[:-1, -1, 2] = move[1:]
    points[-1, -1, 2] = 1
    return points[draw[:, None] | (np.arange(samples_per_seg) == samples_per_seg - 1)]
