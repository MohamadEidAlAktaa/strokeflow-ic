"""BRUSH ingestion. Only load raw pickle files from a trusted source."""

import json
import pickle
from pathlib import Path

import numpy as np

from ..schema import CanonicalStrokeSample, canonicalize_points


def load_brush(root, include_resampled=False, *, y_down=True) -> list[CanonicalStrokeSample]:
    """Read either the BRUSH directory or its parent in stable path order."""
    root = Path(root)
    if (root / "BRUSH").is_dir():
        root /= "BRUSH"
    samples = []
    for writer in sorted(root.iterdir()):
        if not writer.is_dir() or writer.name.startswith("."):
            continue
        for file in sorted(writer.iterdir()):
            if not file.is_file() or file.name.startswith("."):
                continue
            if not include_resampled and file.stem.endswith(("_resample20", "_resample25")):
                continue
            with file.open("rb") as handle:
                text, drawing, label = pickle.load(handle)
            drawing, label = np.asarray(drawing), np.asarray(label)
            n = len(drawing)
            if drawing.shape != (n, 3) or label.ndim != 2 or len(label) != n:
                raise ValueError(f"invalid BRUSH arrays in {file}")
            points, meta = canonicalize_points(drawing[:, :2], drawing[:, 2], y_down=y_down)
            ids = np.full(n, -1, dtype=np.int32)
            assigned = label.any(axis=1)
            if assigned.any():
                ids[assigned] = label[assigned].argmax(axis=1)
            samples.append(
                CanonicalStrokeSample(
                    writer.name, file.name, text, points, ids, np.arange(n) * 0.01, "brush", meta
                )
            )
    return samples


def save_processed_dataset(samples, directory):
    """Pack ragged samples into three contiguous numeric arrays and a JSON index."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    samples = list(samples)
    count = sum(len(s.points) for s in samples)
    points = np.empty((count, 4), np.float32)
    ids = np.full(count, -1, np.int32)
    times = np.zeros(count, np.float32)
    index = []
    start = 0
    for s in samples:
        end = start + len(s.points)
        points[start:end] = s.points
        if s.char_ids is not None:
            ids[start:end] = s.char_ids
        if s.timestamps is not None:
            times[start:end] = s.timestamps
        index.append(
            dict(
                writer_id=s.writer_id,
                sample_id=s.sample_id,
                text=s.text,
                source=s.source,
                meta=s.meta,
                start=start,
                end=end,
                aligned=s.char_ids is not None,
                timed=s.timestamps is not None,
            )
        )
        start = end
    np.savez(directory / "points.npz", points=points, char_ids=ids, timestamps=times)
    (directory / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def load_processed_dataset(directory) -> list[CanonicalStrokeSample]:
    directory = Path(directory)
    index = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    with np.load(directory / "points.npz", allow_pickle=False) as data:
        points, ids, times = data["points"], data["char_ids"], data["timestamps"]
    samples = []
    for row in index:
        span = slice(row.pop("start"), row.pop("end"))
        char_ids = ids[span] if row.pop("aligned") else None
        timestamps = times[span] if row.pop("timed") else None
        samples.append(
            CanonicalStrokeSample(
                points=points[span],
                char_ids=char_ids,
                timestamps=timestamps,
                **row,
            )
        )
    return samples


def load_frozen_dataset(directory):
    """Verify the frozen BRUSH partition and return writer-scoped lookup and manifests."""
    from .splits import build_kshot_eval_manifest, compute_split_hash

    directory = Path(directory)
    splits = json.loads((directory / "splits.json").read_text(encoding="utf-8"))
    if compute_split_hash(splits) != splits["split_hash"]:
        raise ValueError("split hash mismatch")
    frozen = Path(__file__).resolve().parents[3] / "experiments/brush_split_hash.json"
    if directory.resolve() == frozen.parents[1] / "data/processed/brush":
        expected = json.loads(frozen.read_text(encoding="utf-8"))
        if any(splits[key] != value for key, value in expected.items()):
            raise ValueError("BRUSH partition differs from committed split")
    writers = splits["train"] + splits["val"] + splits["test"]
    if len(set(writers)) != len(writers):
        raise ValueError("overlapping writer partitions")
    samples = load_processed_dataset(directory)
    lookup = {(s.writer_id, s.sample_id): s for s in samples}
    if len(lookup) != len(samples) or set(writers) != {s.writer_id for s in samples}:
        raise ValueError("processed dataset does not match frozen writers")
    path = directory / "val_kshot_manifest.json"
    val = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else build_kshot_eval_manifest(samples, splits["val"])
    )
    return splits, lookup, {"val": val, "test": splits["manifest"]}
