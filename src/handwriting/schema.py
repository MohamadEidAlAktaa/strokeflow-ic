"""Canonical, y-up pen trajectories. Lift always means *after* this point."""

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np


@dataclass
class CanonicalStrokeSample:
    writer_id: str
    sample_id: str
    text: str
    points: np.ndarray
    char_ids: np.ndarray | None = None
    timestamps: np.ndarray | None = None
    source: str = "unknown"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.points = np.asarray(self.points, dtype=np.float32)
        if self.points.ndim != 2 or self.points.shape[1] != 4 or not np.isfinite(self.points).all():
            raise ValueError("points must be a finite (N, 4) array")
        n = len(self.points)
        if np.any(self.points[:, 2] < 0):
            raise ValueError("negative nib width")
        if not np.isin(self.points[:, 3], (0, 1)).all() or (n and self.points[-1, 3] != 1):
            raise ValueError("lifts must be binary and terminate the final stroke")
        if self.char_ids is not None:
            ids = np.asarray(self.char_ids)
            if ids.shape != (n,) or not np.isin(ids, np.arange(-1, len(self.text))).all():
                raise ValueError("expected one text index or -1 per point")
            self.char_ids = ids.astype(np.int32, copy=False)
        if self.timestamps is not None:
            self.timestamps = np.asarray(self.timestamps, dtype=np.float32)
            if self.timestamps.shape != (n,) or not np.isfinite(self.timestamps).all():
                raise ValueError("expected one finite timestamp per point")

    @property
    def geometry(self) -> np.ndarray:
        """A width-free copy in [x, y, lift] order."""
        return self.points[:, [0, 1, 3]]


def stroke_slices(lifts: np.ndarray) -> Iterator[slice]:
    start = 0
    for end in np.flatnonzero(lifts):
        yield slice(start, end + 1)
        start = end + 1
    if start < len(lifts):
        yield slice(start, len(lifts))


def canonicalize_points(xy, lifts, widths=None, y_down=True) -> tuple[np.ndarray, dict]:
    """Return normalized points and raw transform parameters.

    Use the 10th and 90th percentiles of y-up ink density as baseline and
    body top. The stored baseline is in the original input coordinate system.
    For flat ink use the full span, then unit scale if no height is observable.
    """
    xy = np.asarray(xy, dtype=np.float64)
    n = len(xy)
    lifts = np.asarray(lifts)
    widths = np.zeros(n) if widths is None else np.asarray(widths, dtype=float)
    if xy.shape != (n, 2) or lifts.shape != (n,) or widths.shape != (n,):
        raise ValueError("expected (N, 2) coordinates and one lift and width per point")
    if not (
        np.isfinite(xy).all()
        and np.isfinite(widths).all()
        and np.isin(lifts, (0, 1)).all()
        and (widths >= 0).all()
    ):
        raise ValueError("invalid coordinates, widths or lifts")

    sign = -1 if y_down else 1
    y = sign * xy[:, 1]
    base, top = np.percentile(y, [10, 90]) if n else (0.0, 0.0)
    height = float(top - base)
    if height < 1e-6:
        height = float(np.ptp(y)) if n else 0.0
        if height < 1e-6:
            height = 1.0
    x0 = float(xy[0, 0]) if n else 0.0
    points = np.column_stack(
        ((xy[:, 0] - x0) / height, (y - base) / height, widths / height, lifts)
    ).astype(np.float32)
    if n:
        points[-1, 3] = 1
    meta = dict(
        baseline_y=float(sign * base),
        x_height=height,
        raw_scale=1 / height,
        origin_x=x0,
        y_down=bool(y_down),
        nib_width_px=float(np.median(widths)) if n else 0.0,
    )
    return points, meta
