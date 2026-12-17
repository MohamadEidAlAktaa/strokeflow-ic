"""Convert pixel ink and pack extra writers in the primary corpus's coordinate system."""

import json
from pathlib import Path

import numpy as np

from ..repr.abs_coords import ChannelStats
from ..schema import CanonicalStrokeSample, canonicalize_points
from .cache import _write_cache
from .derender_filter import smooth_savgol_strokes

# Median y-up 5th and 95th percentiles in the BRUSH training partition.
TYPOGRAPHIC_SPANS = {
    (False, False): (0.026, 0.957),
    (True, False): (-0.030, 1.096),
    (False, True): (-0.392, 0.934),
    (True, True): (-0.168, 1.144),
}
# Cursive IAM p02/p98 spans calibrated on IAM-train for flat dx/ch (~0.83-0.91, matching BRUSH w_bar=0.87).
IAM_TYPOGRAPHIC_SPANS = {
    (False, False): (0.0, 0.96),
    (True, False): (0.0, 1.45),
    (False, True): (-0.65, 0.96),
    (True, True): (-0.65, 1.45),
}
ASCENDERS = frozenset("bdfhkltABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
DESCENDERS = frozenset("gjpqy,;")


def canonicalize_word_typographic(
    xy, lifts, text, *, widths=None, y_down=True, spans=None, percentiles=(5, 95)
) -> tuple[np.ndarray, dict]:
    """Recover a tight word crop's baseline and scale from its letter shapes."""
    if " " in text.strip() or len(xy) < 5:
        return canonicalize_points(xy, lifts, widths, y_down)
    xy = np.asarray(xy, dtype=np.float64)
    sign = -1 if y_down else 1
    y = sign * xy[:, 1]
    lo_raw, hi_raw = np.percentile(y, percentiles)
    if hi_raw - lo_raw < 1e-6:
        return canonicalize_points(xy, lifts, widths, y_down)
    key = (not ASCENDERS.isdisjoint(text), not DESCENDERS.isdisjoint(text))
    lo_tgt, hi_tgt = (spans or TYPOGRAPHIC_SPANS)[key]
    scale = float((hi_tgt - lo_tgt) / (hi_raw - lo_raw))
    widths = np.zeros(len(xy)) if widths is None else np.asarray(widths, dtype=float)
    x0 = float(xy[0, 0])
    points = np.column_stack(
        ((xy[:, 0] - x0) * scale, (y - lo_raw) * scale + lo_tgt, widths * scale, lifts)
    ).astype(np.float32)
    points[-1, 3] = 1
    return points, dict(
        baseline_y=float(sign * (lo_raw - lo_tgt / scale)),
        x_height=1 / scale,
        raw_scale=scale,
        origin_x=x0,
        y_down=bool(y_down),
        nib_width_px=float(np.median(widths)),
        typographic_key=key,
    )


def ink_strokes_to_sample(
    strokes,
    text,
    writer_id,
    sample_id,
    *,
    source="inksight",
    typographic_norm: bool = False,
    spans=None,
    percentiles=(5, 95),
) -> CanonicalStrokeSample | None:
    paths = [np.asarray(path, dtype=np.float32) for path in strokes if len(path)]
    n = sum(map(len, paths))
    if not n or (n >= 480 and n / max(1, len(text)) > 50):
        return None
    lifts = np.zeros(n, dtype=np.float32)
    lifts[np.cumsum(list(map(len, paths))) - 1] = 1
    ink = smooth_savgol_strokes(
        np.column_stack((np.concatenate(paths), lifts)), window=5, polyorder=2
    )
    if typographic_norm:
        points, meta = canonicalize_word_typographic(
            ink[:, :2], lifts, text, spans=spans, percentiles=percentiles
        )
    else:
        points, meta = canonicalize_points(ink[:, :2], lifts, y_down=True)
    return CanonicalStrokeSample(
        str(writer_id), str(sample_id), text, points, source=source, meta=meta
    )


def _phrase(words, gap):
    first = words[0]
    points, labels = [], []
    offset = 0
    for word in words:
        part = word.points.copy()
        if points:
            part[:, 0] += points[-1][:, 0].max() + gap - part[:, 0].min()
        points.append(part)
        if word.char_ids is not None:
            labels.append(np.where(word.char_ids < 0, -1, word.char_ids + offset))
        offset += len(word.text) + 1
    ids = [w.sample_id for w in words]
    meta = {k: first.meta[k] for k in ("line_id", "split") if k in first.meta}
    return CanonicalStrokeSample(
        first.writer_id,
        "line:" + "+".join(ids),
        " ".join(w.text for w in words),
        np.concatenate(points),
        char_ids=np.concatenate(labels) if len(labels) == len(words) else None,
        source=first.source,
        meta=dict(meta, word_ids=ids),
    )


def stitch_line_samples(
    word_samples: list[CanonicalStrokeSample], *, space_gap: float = 0.85, max_chars: int = 36
) -> list[CanonicalStrokeSample]:
    """Pack one line in reading order. Singles remain available in the word corpus."""
    words = [w for w in word_samples if w is not None and w.text.strip() and len(w.points)]
    if len(words) < 2:
        return []
    if len({w.writer_id for w in words}) > 1 or any(
        len({w.meta[key] for w in words if key in w.meta}) > 1 for key in ("line_id", "split")
    ):
        raise ValueError("expected words from one writer, line and partition")
    if all("word_pos" in w.meta for w in words):
        words.sort(key=lambda w: int(w.meta["word_pos"]))
    result, chunk = [], []
    length = 0
    for word in words:
        if length + bool(chunk) + len(word.text) > max_chars:
            if len(chunk) >= 2:
                result.append(_phrase(chunk, space_gap))
            chunk, length = [], 0
        if len(word.text) <= max_chars:
            length += bool(chunk) + len(word.text)
            chunk.append(word)
    if len(chunk) >= 2:
        result.append(_phrase(chunk, space_gap))
    return result


def build_extra_cache(
    samples,
    directory,
    *,
    reference_stats: ChannelStats,
    eps: float = 0.02,
    step: float = 0.10,
    workers: int = 1,
) -> Path:
    """Pack training ink by default. Honor explicit per-writer split metadata."""
    directory = Path(directory)
    samples = list(samples)
    if not samples:
        raise ValueError("no samples for extra cache")
    partitions = {}
    for sample in samples:
        split = sample.meta.get("split", "train")
        if (
            split not in ("train", "val", "test")
            or partitions.setdefault(sample.writer_id, split) != split
        ):
            raise ValueError("invalid or overlapping writer partitions")
    train = sorted(w for w, split in partitions.items() if split == "train")
    _write_cache(
        samples,
        {"train": train},
        directory,
        reference_stats.representation,
        reference_stats.w_bar,
        step,
        eps,
        workers,
        reference_stats=reference_stats,
    )
    meta = dict(
        representation=reference_stats.representation,
        w_bar=reference_stats.w_bar,
        samples=len(samples),
        writers=len(partitions),
        train_writers=train,
        step=step,
        eps=eps,
    )
    (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return directory
