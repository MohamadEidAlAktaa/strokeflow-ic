import numpy as np
import pytest
from scipy.spatial import cKDTree

from handwriting import CanonicalStrokeSample
from handwriting.data.synthetic import SyntheticWriterGenerator
from handwriting.repr.benchmark import run_benchmark
from handwriting.repr.metrics import (
    chamfer_distance,
    geometric_moments,
    raster_metrics,
    reconstruction_metrics,
)
from handwriting.repr.r1_arclength import (
    decode_r1,
    dequantize_lifts,
    encode_r1,
    quantize_lifts,
    resample_polyline,
)
from handwriting.repr.r2_bezier import decode_r2, encode_r2


def test_r1_exact_offsets_nearest_labels_and_no_pen_up_sampling():
    sample = CanonicalStrokeSample(
        "abc",
        "id",
        "a字",
        [[0, 2, 1, 0], [0.6, 2, 0.5, 0], [1, 2, 0.5, 1], [8, -3, 0, 1]],
        [0, 1, -1, 1],
    )
    seq, ids = encode_r1(sample, step=0.25)
    expected = np.array([[0, 2, 0], [0.25, 2, 0], [0.5, 2, 0], [0.75, 2, 0], [1, 2, 1], [8, -3, 1]])
    np.testing.assert_allclose(decode_r1(seq), expected)
    np.testing.assert_array_equal(seq[-1], [7, -5, 1])
    np.testing.assert_array_equal(ids, [0, 0, 1, 1, -1, 1])
    assert ids.dtype == np.int32


def test_r1_uses_arc_and_retains_endpoints():
    data = [[0, 1, 0], [0, 1, 0], [0, 0, 0], [1, 0, 1]]
    seq, ids = encode_r1(data, 0.51)
    assert ids is None and len(seq) == 5
    np.testing.assert_allclose(decode_r1(seq)[:, :2], [[0, 1], [0, 0.5], [0, 0], [0.5, 0], [1, 0]])


def test_pen_dequantization_threshold_and_range():
    lifts = np.tile([0, 1], 1000)
    values = dequantize_lifts(lifts, rng=4)
    np.testing.assert_array_equal(values, dequantize_lifts(lifts, rng=4))
    noise = values - (2 * lifts - 1)
    assert abs(noise).max() <= 0.3 and 0.15 < noise.std() < 0.2
    np.testing.assert_array_equal(lifts, quantize_lifts(values))
    np.testing.assert_array_equal(quantize_lifts([-1, 0, 0.001]), [0, 0, 1])
    with pytest.raises(ValueError):
        dequantize_lifts(lifts, delta=1)


@pytest.mark.parametrize(
    "data",
    [
        np.empty((0, 3)),
        np.array([[0, 1, 1]]),
        np.array([[0, 1, 1], [0, 1, 1], [1, 2, 1]]),
        np.array([[0, 0, 0], [0, 0, 1]]),
        np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]]),
    ],
)
def test_finite_degenerate_curves_and_lifts(data):
    seq, _ = encode_r1(data)
    tokens = encode_r2(data)
    assert tokens.shape[1] == 6 and np.isfinite(tokens).all()
    for points in (decode_r1(seq), decode_r2(tokens)):
        assert points.shape[1] == 3 and np.isfinite(points).all()
        assert points[:, 2].sum() == data[:, 2].sum()
        assert np.isfinite(list(geometric_moments(points).values())).all()
        assert np.isfinite(list(reconstruction_metrics(data, points).values())).all()


def test_r2_reconstruct_known_cubic_and_pen_up_position():
    # Control polygon (0,1) (0,2) (1,2) (1,1), then jump by (-1,2).
    tokens = [[0, 1, 0, 0, np.pi / 2, 1], [1, 0, 1, 1, -np.pi / 2, 0], [-1, 2, 0, 0, 0, 1]]
    np.testing.assert_allclose(
        decode_r2(tokens, 2), [[0, 1, 0], [0.5, 1.75, 0], [1, 1, 1], [0, 3, 1]]
    )


def test_r2_move_flags_and_width_independence():
    sample = SyntheticWriterGenerator().generate("ink!")
    tokens = encode_r2(sample)
    moves = tokens[:, -1] == 1
    assert moves.sum() == sample.points[:, -1].sum()
    assert moves[0] and np.all(tokens[moves, 2:4] == 0)
    assert np.all(tokens[~moves, 2:4] > 0)
    points = decode_r2(tokens)
    np.testing.assert_allclose(
        points[points[:, 2] == 1, :2], sample.points[sample.points[:, 3] == 1, :2], atol=1e-6
    )
    sample.points[:, 2] = 123
    np.testing.assert_array_equal(encode_r2(sample), tokens)
    np.testing.assert_array_equal(encode_r1(sample)[0], encode_r1(sample.geometry)[0])


def test_r2_corner_is_endpoint_with_shared_bisector_tangent():
    data = [[0, 0, 0], [1, 0, 0], [1, 1, 1]]
    tokens = encode_r2(data)
    np.testing.assert_allclose(tokens[:, 4], [0, np.pi / 4, np.pi / 2], atol=1e-6)
    points = decode_r2(tokens, 16384)[:, :2]
    np.testing.assert_allclose(points[16384], [1, 0])
    tangents = np.diff(points[16383:16386], axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    np.testing.assert_allclose(tangents, np.full((2, 2), 2**-0.5), atol=0.003)


def test_r2_recursive_error_bound_and_determinism():
    x = np.linspace(0, 6, 121)
    data = np.column_stack([x, 0.4 * np.sin(3 * x), x == 6])
    tokens = encode_r2(data, eps=0.02)
    assert 2 < len(tokens) < len(data)
    assert len(encode_r2(data, eps=0.003)) > len(tokens)
    np.testing.assert_array_equal(encode_r2(data), tokens)
    dense = decode_r2(tokens, samples_per_seg=256)
    a, b = [resample_polyline(s, step=0.001)[0][:, :2] for s in (data, dense)]
    for left, right in ((a, b), (b, a)):
        assert cKDTree(left).query(right)[0].max() <= 0.021


def test_raster_chamfer_and_no_bridge_between_strokes():
    dots = [[0, 0, 1], [1, 0, 1]]
    line = [[0, 0, 0], [1, 0, 1]]
    assert reconstruction_metrics(dots, dots) == {"chamfer": 0, "iou": 1, "l1": 0}
    overlap = raster_metrics(dots, line, pixels_per_unit=10)
    assert overlap["iou"] == pytest.approx(2 / 11) and overlap["l1"] > 0
    assert chamfer_distance(dots, line) == pytest.approx(chamfer_distance(line, dots))
    assert chamfer_distance([[0, 0, 1]], [[3, 4, 1]]) == 5
    with pytest.raises(ValueError):
        chamfer_distance(dots, np.empty((0, 3)))


def test_moments_exclude_pen_up_jumps_and_respect_orientation():
    data = [[0, 0, 0], [1, 1, 1], [11, 1, 0], [10, 0, 1]]
    m = geometric_moments(data)
    assert m["mean_slant_angle"] == pytest.approx(45)
    assert m["mean_stroke_length"] == pytest.approx(np.sqrt(2))
    assert m["aspect_ratio"] == 11 and m["pen_lift_ratio"] == 0.5
    assert geometric_moments([[0, 0, 0], [1, 0.125, 1]])["baseline_slope"] == 0.125


def test_synthetic_benchmark_has_finite_metrics_and_compression():
    for row in run_benchmark():
        assert row["r1_steps"] > 3 * row["r2_tokens"]
        for key in ("r1", "r2"):
            values = row[key]
            assert 0 <= values["chamfer"] < 0.01
            assert 0.5 < values["iou"] <= 1
            assert 0 <= values["l1"] < 0.05


@pytest.mark.parametrize("bad", [np.zeros((1, 4)), np.full((2, 3), np.nan), np.zeros(2)])
def test_decoders_reject_invalid_arrays(bad):
    with pytest.raises(ValueError):
        decode_r1(bad)
    with pytest.raises(ValueError):
        decode_r2(bad)


def test_invalid_resampling_and_fitting_parameters():
    points = [[0, 1, 1]]
    with pytest.raises(ValueError):
        encode_r1(points, step=0)
    with pytest.raises(ValueError):
        encode_r2(points, eps=0)
    with pytest.raises(ValueError):
        decode_r2([[0, 1, 0, 0, 0, 0]])
    with pytest.raises(ValueError):
        decode_r2([[0, 1, 0, 0, np.nan, 1]])
