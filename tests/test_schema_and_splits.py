import json
import pickle

import numpy as np
import pytest

from handwriting import CanonicalStrokeSample, canonicalize_points
from handwriting.data.brush import (
    load_brush,
    load_processed_dataset,
    save_processed_dataset,
)
from handwriting.data.splits import (
    build_frozen_splits,
    build_kshot_eval_manifest,
    compute_split_hash,
)


def test_normalize_screen_and_cartesian_and_width():
    xy = np.column_stack([np.arange(11) + 17, np.arange(11) * 3 + 80])
    lifts = np.zeros(11)
    lifts[4] = 1
    raw = xy.copy()
    points, meta = canonicalize_points(xy, lifts, np.full(11, 6))
    cartesian, _ = canonicalize_points(xy * [1, -1], lifts, y_down=False)
    assert points.dtype == np.float32 and points[0, 0] == 0
    assert meta["x_height"] == 24 and meta["baseline_y"] == 107
    np.testing.assert_allclose(points[:, 2], 0.25)
    np.testing.assert_allclose(np.percentile(points[:, 1], [10, 90]), [0, 1])
    assert np.all(np.diff(points[:, 1]) < 0)
    np.testing.assert_array_equal(points[:, :2], cartesian[:, :2])
    np.testing.assert_array_equal(np.flatnonzero(points[:, 3]), [4, 10])
    np.testing.assert_array_equal(xy, raw)
    assert not lifts[-1]


@pytest.mark.parametrize("n", [0, 1, 2, 10])
def test_degenerate(n):
    points, meta = canonicalize_points(np.full((n, 2), 123), np.zeros(n))
    assert points.shape == (n, 4) and np.isfinite(points).all()
    assert meta["x_height"] > 0 and np.all(points[:, :3] == 0)


def test_percentile_normalization_resists_extreme_outliers():
    y = np.repeat([0.0, 1.0, 1000.0], [100, 100, 1])
    _, meta = canonicalize_points(np.column_stack([y, y]), y * 0, y_down=False)
    assert meta["x_height"] == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(points=[[0, 0, 1]]),
        dict(points=[[0, 0, 0, 0]]),
        dict(points=[[0, np.nan, 0, 1]]),
        dict(points=[[0, 0, -1, 1]]),
        dict(char_ids=[1]),
        dict(char_ids=[0, -1]),
        dict(timestamps=[np.inf]),
    ],
)
def test_schema_validates(kwargs):
    kwargs.setdefault("points", [[0, 1, 0, 1]])
    with pytest.raises(ValueError):
        CanonicalStrokeSample("w", "id", "あ", **kwargs)


def test_brush_ingest_and_processed_round_trip(tmp_path):
    path = tmp_path / "BRUSH" / "05"
    path.mkdir(parents=True)
    drawing = [[0, 2, 0], [1, 3, 1], [2, 1, 0], [3, 2, 1]]
    labels = np.array([[1, 0], [0, 0], [0, 1], [0, 1]])
    for name in ("03", "03_resample20", "03_resample25.pkl"):
        (path / name).write_bytes(pickle.dumps(["س字", drawing, labels]))
    assert len(load_brush(path.parent, include_resampled=True)) == 3
    (sample,) = load_brush(tmp_path)
    assert (sample.writer_id, sample.sample_id, sample.source) == ("05", "03", "brush")
    assert sample.char_ids.dtype == np.int32 and sample.timestamps.dtype == np.float32
    np.testing.assert_array_equal(sample.char_ids, [0, -1, 1, 1])
    np.testing.assert_array_equal(sample.points[:, 3], [0, 1, 0, 1])
    np.testing.assert_allclose(sample.timestamps, [0, 0.01, 0.02, 0.03])
    cache = tmp_path / "processed"
    other = CanonicalStrokeSample("w2", "a", ".", [[0, 1, 0.2, 1]])
    save_processed_dataset(iter([sample, other]), cache)
    assert (cache / "index.json").exists() and (cache / "points.npz").exists()
    first, second = load_processed_dataset(cache)
    for attr in ("points", "char_ids", "timestamps"):
        np.testing.assert_array_equal(getattr(first, attr), getattr(sample, attr))
    assert first.text == "س字" and first.source == "brush" and first.meta == sample.meta
    np.testing.assert_array_equal(second.points, other.points)
    assert second.char_ids is second.timestamps is None
    save_processed_dataset([], cache)
    assert load_processed_dataset(cache) == []


def _samples(n_writers, count):
    return [
        CanonicalStrokeSample(str(w), str(i), "أ" + chr(945 + i), [[0, 0, 0, 1]])
        for w in range(n_writers)
        for i in range(count)
    ]


def test_frozen_partitions_and_digest():
    samples = _samples(170, 4)
    result = build_frozen_splits(samples)
    train, val, test = [set(result[key]) for key in ("train", "val", "test")]
    assert list(map(len, (train, val, test))) == [135, 15, 20]
    assert len(train | val | test) == 170
    assert {r["writer_id"] for r in result["manifest"]} == test
    assert build_frozen_splits(reversed(samples)) == result
    assert len(bytes.fromhex(result["split_hash"])) == 32
    assert compute_split_hash(json.loads(json.dumps(result))) == result["split_hash"]
    changed = build_frozen_splits(samples, seed=3)
    assert changed["split_hash"] != result["split_hash"]
    result["manifest"][0]["reference_ids"][0] = "edited"
    assert compute_split_hash(result) != result["split_hash"]


def test_kshot_nested_prompts_and_exact_character_sets():
    samples = _samples(2, 27)
    rows = build_kshot_eval_manifest(samples, ["1"])
    assert [r["k"] for r in rows] == [1, 3, 5, 10, 25]
    text = {s.sample_id: s.text for s in samples if s.writer_id == "1"}
    previous = []
    for row in rows:
        refs = row["reference_ids"]
        assert len(set(refs)) == row["k"] and refs[: len(previous)] == previous
        previous = refs
        seen = set("".join(text[i] for i in refs))
        assert {t["sample_id"] for t in row["targets"]} == set(text) - set(refs)
        for target in row["targets"]:
            assert set(target["seen_chars"]) == seen
            assert set(target["unseen_chars"]) == set(text[target["sample_id"]]) - seen


def test_manifest_requires_disjoint_examples_and_unique_ids():
    samples = _samples(1, 1)
    assert build_kshot_eval_manifest(samples, ["0"]) == []
    with pytest.raises(ValueError, match="duplicate"):
        build_kshot_eval_manifest(samples * 2, ["0"])
    with pytest.raises(ValueError):
        build_frozen_splits(samples, train_frac=0.9, val_frac=0.2)
