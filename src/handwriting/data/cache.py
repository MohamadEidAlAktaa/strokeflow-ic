"""Packed ragged absolute strokes. Each lookup returns views into resident arrays."""

import json
import random
from dataclasses import dataclass, replace
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..repr.abs_coords import ChannelStats, chord_coords, handle_offsets, ramp, raw_geometry
from ..repr.metrics import moment_vector


@dataclass(frozen=True)
class CachedStroke:
    geom: np.ndarray
    pen: np.ndarray
    char_ids: np.ndarray
    text: str
    writer_id: str
    sample_id: str
    moments: np.ndarray
    w_bar: float
    word_ids: tuple[str, ...] = ()

    def select_characters(self, indices, text, char_ids):
        """Remove strokes, resetting the ramp and breaking curves across gaps."""
        geom = self.geom[indices]
        geom[:, 0] += ramp(len(self.pen), len(self.text), self.w_bar)[indices]
        geom[:, 0] -= geom[0, 0] + ramp(len(indices), len(text), self.w_bar)
        pen = self.pen[indices]
        gaps = np.diff(indices) != 1
        if geom.shape[1] == 6:  # R2 move precedes a stroke.
            starts = np.r_[True, gaps]
            pen[starts] = 1
            geom[starts, 2:] = 0
        else:  # R1 lift follows a stroke.
            pen[np.r_[gaps, True]] = 1
        return replace(self, geom=geom, pen=pen, text=text, char_ids=char_ids)

    def affine(self, matrix):
        """Transform the fitted curve in physical units, keeping the original ramp."""
        geom = self.geom.copy()
        x = ramp(len(geom), len(self.text), self.w_bar)
        xy = geom[:, :2].astype(float)
        xy[:, 0] += x
        if geom.shape[1] == 6:
            d = np.diff(xy, axis=0, prepend=xy[:1])
            offsets = handle_offsets(d, geom[:, 2:].reshape(-1, 2, 2))
            shape = chord_coords(d @ matrix.T, offsets @ matrix.T)
            geom[:, 2:] = shape.reshape(len(geom), 4)
        xy = xy @ matrix.T
        xy[:, 0] -= x
        geom[:, :2] = xy
        return replace(self, geom=geom)


def derender_noise(
    sample: CachedStroke,
    rng: random.Random,
    *,
    jitter_std: float = 0.012,
    split_prob: float = 0.06,
    handle_noise: float = 0.02,
) -> CachedStroke:
    """Perturb unnormalized cached coordinates, leaving both endpoints unsplit."""
    if not 0 <= split_prob <= 1 or min(jitter_std, handle_noise) < 0:
        raise ValueError("invalid derender noise settings")
    noise = np.random.default_rng(rng.getrandbits(64))
    geom, pen = sample.geom.copy(), sample.pen.copy()
    geom[:, :2] += noise.normal(0, jitter_std, (len(pen), 2))
    split = (pen == 0) & (noise.random(len(pen)) < split_prob)
    split[:1] = split[-1:] = False
    pen[split] = 1
    if geom.shape[1] == 6:
        draw = pen == 0
        geom[draw, 2:] += noise.normal(0, handle_noise, (draw.sum(), 4))
        geom[split, 2:] = 0
    return replace(sample, geom=geom, pen=pen)


def affine_pair(refs, target, *, slant, sx, sy):
    """Shared x shear (slant in degrees) and independent positive axis scales."""
    if not np.isfinite([sx, sy, slant]).all() or min(sx, sy) <= 0:
        raise ValueError("affine augmentation requires positive scales and finite parameters")
    matrix = np.array([[sx, np.tan(np.deg2rad(slant))], [0, sy]])
    return [r.affine(matrix) for r in refs], target.affine(matrix)


def fit_stroke(sample, representation, w_bar, step, eps):
    geom, pen, ids = raw_geometry(sample, representation, w_bar, step=step, eps=eps)
    return CachedStroke(
        geom,
        pen,
        ids,
        sample.text,
        sample.writer_id,
        sample.sample_id,
        moment_vector(sample).astype(np.float32),
        w_bar,
        tuple(sample.meta.get("word_ids", ())),
    )


def _channel_stats(representation, w_bar, geom, pen, train_mask):
    mean, std = [], []
    for i in range(geom.shape[1]):
        valid = train_mask if i < 2 else train_mask & (pen == 0)
        values = geom[:, i][valid]
        mean.append(values.mean(dtype=float) if values.size else 0)
        std.append(max(values.std(dtype=float), 1.01e-4) if values.size else 1)
    return ChannelStats(representation, w_bar, mean, std)


def build_cache(samples, splits, directory, representation, *, step=0.10, eps=0.02, workers=1):
    """Fit all phrases once. Retain complete references and filter long targets at training."""
    directory = Path(directory)
    samples = list(samples)
    writers = set(splits["train"])
    if writers.intersection(set(splits.get("val", ())) | set(splits.get("test", ()))):
        raise ValueError("overlapping writer partitions")
    train = [s for s in samples if s.writer_id in writers and len(s.points)]
    if not train:
        raise ValueError("no training ink")
    w_bar = float(np.mean([float(np.ptp(s.points[:, 0])) / max(len(s.text), 1) for s in train]))
    return _write_cache(samples, splits, directory, representation, w_bar, step, eps, workers)


def _write_cache(
    samples, splits, directory, representation, w_bar, step, eps, workers, *, reference_stats=None
):
    """Use one packed format for fitted and externally normalized corpora."""
    writers = set(splits["train"])
    fit = partial(fit_stroke, representation=representation, w_bar=w_bar, step=step, eps=eps)
    if workers == 1:
        rows = list(map(fit, samples))
    else:
        with Pool(workers) as pool:
            rows = list(pool.imap(fit, samples, chunksize=16))
    lengths = np.array([len(s.pen) for s in rows])
    geom = np.concatenate([s.geom for s in rows])
    pen = np.concatenate([s.pen for s in rows]).astype(np.uint8)
    extra = {}
    if reference_stats is None:
        train_mask = np.repeat([s.writer_id in writers for s in rows], lengths)
        stats = _channel_stats(representation, w_bar, geom, pen, train_mask)
    else:
        stats = reference_stats
        extra["reference_stats"] = np.r_[np.float64(w_bar), stats.mean, stats.std]
    if any(s.word_ids for s in rows):
        extra["word_ids"] = [json.dumps(s.word_ids) for s in rows]
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / "strokes.npz",
        geom=geom,
        pen=pen,
        char_ids=np.concatenate([s.char_ids for s in rows]),
        offsets=np.r_[0, lengths.cumsum()],
        moments=np.stack([s.moments for s in rows]),
        text=[s.text for s in rows],
        writer_id=[s.writer_id for s in rows],
        sample_id=[s.sample_id for s in rows],
        split_hash=splits.get("split_hash", ""),
        train_writers=sorted(writers),
        step=step,
        eps=eps,
        representation=representation,
        **extra,
    )
    stats.save(directory / "stats.json")
    return stats


class CachedStrokeDataset:
    """Load once. Index by integer or (writer_id, sample_id), including repeated IDs."""

    def __init__(self, directory, *, splits=None):
        directory = Path(directory)
        self.stats = stats = ChannelStats.load(directory / "stats.json")
        with np.load(directory / "strokes.npz", allow_pickle=False) as data:
            self.step, self.eps = float(data["step"]), float(data["eps"])
            train = set(data["train_writers"].tolist())
            self.train_writers = train
            self.directory = directory
            reference = data.get("reference_stats")
            word_ids = data.get("word_ids")
            if splits is not None and (
                str(data["split_hash"]) != splits.get("split_hash", "")
                or train != set(splits["train"])
            ):
                raise ValueError("cache split mismatch")
            if str(data["representation"]) != stats.representation:
                raise ValueError("cache representation mismatch")
            geom, pen, ids = data["geom"], data["pen"], data["char_ids"]
            writers, names, texts = (data[k].tolist() for k in ("writer_id", "sample_id", "text"))
            moments, offsets = data["moments"], data["offsets"]
        self.rows = []
        for i, (writer, name, text) in enumerate(zip(writers, names, texts, strict=True)):
            span = slice(offsets[i], offsets[i + 1])
            self.rows.append(
                CachedStroke(
                    geom[span],
                    pen[span],
                    ids[span],
                    text,
                    writer,
                    name,
                    moments[i],
                    stats.w_bar,
                    tuple(json.loads(word_ids[i])) if word_ids is not None else (),
                )
            )
        self.lookup = {(s.writer_id, s.sample_id): s for s in self.rows}
        if not np.isfinite(geom).all() or not np.isfinite(moments).all() or (pen > 1).any():
            raise ValueError("invalid cached geometry, moments or pen flags")
        if len(self.lookup) != len(self.rows):
            raise ValueError("duplicate cached sample")
        if reference is not None:
            # Extra corpora use the primary statistics, never their own distribution.
            expected = np.r_[np.float64(stats.w_bar), stats.mean, stats.std]
            if not np.array_equal(reference, expected):
                raise ValueError("cache reference normalization mismatch")
            return
        valid = np.repeat([w in train for w in writers], np.diff(offsets))
        # Validate one channel at a time to avoid a second full-size geometry array.
        actual = _channel_stats(stats.representation, stats.w_bar, geom, pen, valid)
        if not (np.allclose(actual.mean, stats.mean) and np.allclose(actual.std, stats.std)):
            raise ValueError("cache normalization mismatch")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.lookup[index] if isinstance(index, tuple) else self.rows[index]
