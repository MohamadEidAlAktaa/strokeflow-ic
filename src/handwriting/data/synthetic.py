"""Seeded synthetic writers with persistent allographs and smooth spatial warps."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates

from ..schema import CanonicalStrokeSample
from .glyphs import GLYPHS


@dataclass(frozen=True)
class WriterProfile:
    slant_deg: float
    x_height_ratio: float
    aspect: float
    curvature_gain: float
    join_mode: str
    allograph_map: dict[str, int]
    gp_warp_seed: int
    spacing: float


def _cov_factor(size):
    # Squared-exponential GP sampled on a 0.1 grid, length scale 0.3.
    d = np.subtract.outer(np.arange(size), np.arange(size)) / 3
    return np.linalg.cholesky(np.exp(-0.5 * d**2) + np.eye(size) * 1e-9)


_X, _Y = _cov_factor(24), _cov_factor(30)


@lru_cache(maxsize=512)
def _field(seed, char):
    rng = np.random.default_rng([seed, ord(char)])
    noise = rng.standard_normal((2, len(_X), len(_Y)))
    along_x = np.einsum("ij,cjk->cik", _X, noise)
    return np.einsum("cik,jk->cij", along_x, _Y)


def _connector(start, end):
    n = max(3, int(np.ceil(np.linalg.norm(end - start) / 0.045)))
    t = np.arange(1, n)[:, None] / n
    control = [(start[0] + end[0]) / 2, min(start[1], end[1]) - 0.08]
    return (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t**2 * end


class SyntheticWriterGenerator:
    """One instance per writer. Reuse it to generate independent repetitions.

    Unknown glyphs raise KeyError. Extend the Unicode registry with
    glyphs.register_glyph before constructing a writer.
    """

    def __init__(
        self, seed=42, writer_id=None, *, join_mode=None, profile=None, widened_style: bool = False
    ):
        self.rng = rng = np.random.default_rng(seed)
        self.writer_id = writer_id or f"synthetic-{seed}"
        self.count = 0
        if profile is None:
            profile = WriterProfile(
                slant_deg=float(rng.uniform(-24, 24) if widened_style else rng.normal(0, 12)),
                x_height_ratio=float(
                    rng.uniform(0.75, 1.30) if widened_style else rng.lognormal(np.log(2 / 3), 0.08)
                ),
                aspect=float(rng.uniform(0.65, 1.45) if widened_style else rng.lognormal(0, 0.13)),
                curvature_gain=float(
                    rng.uniform(0.6, 1.6) if widened_style else rng.uniform(0.7, 1.4)
                ),
                join_mode=join_mode or str(rng.choice(["none", "partial", "full"])),
                allograph_map={c: int(rng.integers(len(forms))) for c, forms in GLYPHS.items()},
                gp_warp_seed=int(rng.integers(2**32)),
                spacing=float(
                    rng.uniform(-0.08, 0.35) if widened_style else rng.uniform(0.12, 0.34)
                ),
            )
        if profile.join_mode not in ("none", "partial", "full"):
            raise ValueError("unknown join mode")
        self.theta = profile

    def _shape(self, char, stroke, origin):
        p = self.theta
        coords = (stroke * 10 + [3, 8]).T
        warp = np.column_stack(
            [map_coordinates(axis, coords, mode="nearest") for axis in _field(p.gp_warp_seed, char)]
        )
        xy = stroke + 0.04 * p.curvature_gain * warp
        # Keep the body height fixed. Vary ascenders and descenders relative to it.
        extra = xy[:, 1] - xy[:, 1].clip(0, 1)
        xy[:, 1] += extra * (2 / (3 * p.x_height_ratio) - 1)
        xy[:, 0] = p.aspect * xy[:, 0] + np.tan(np.deg2rad(p.slant_deg)) * xy[:, 1]
        return origin + xy + self.rng.normal(0, 0.002, xy.shape)

    def generate(self, text, sample_id=None) -> CanonicalStrokeSample:
        p = self.theta
        pen_x = 0.0
        can_join = False
        chunks, labels = [], []

        def append(xy, index, lift=True):
            block = np.zeros((len(xy), 4))
            block[:, :2] = xy
            block[-1, 3] = lift
            chunks.append(block)
            labels.append(np.full(len(xy), index, np.int32))

        for i, char in enumerate(text):
            if char.isspace():
                pen_x += 0.65 * p.aspect
                can_join = False
                continue
            glyph = GLYPHS[char][p.allograph_map[char]]
            origin = [pen_x, 0.0] + self.rng.normal(0, 0.009, 2)
            strokes = [self._shape(char, s, origin) for s in glyph.strokes]
            if (
                can_join
                and glyph.joinable
                and (
                    p.join_mode == "full" or (p.join_mode == "partial" and self.rng.random() < 0.5)
                )
            ):
                chunks[-1][-1, 3] = 0
                append(_connector(chunks[-1][-1, :2], strokes[0][0]), -1, lift=False)
            for stroke in strokes:
                append(stroke, i)
            # Avoid extending isolated dots and crossbars into the next glyph.
            can_join = glyph.joinable and len(strokes) == 1
            pen_x += glyph.advance * p.aspect + p.spacing

        points = np.concatenate(chunks) if chunks else np.empty((0, 4))
        if len(points):
            points[:, 0] -= points[0, 0]
        ids = np.concatenate(labels) if labels else np.empty(0, np.int32)
        self.count += 1
        return CanonicalStrokeSample(
            self.writer_id,
            sample_id or f"{self.writer_id}-{self.count}",
            text,
            points,
            ids,
            source="synthetic",
            meta={"baseline_y": 0.0, "x_height": 1.0},
        )
