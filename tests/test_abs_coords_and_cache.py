"""Regression checks for absolute flow, cache geometry and the two training CLIs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from test_models import _fixture_files

from handwriting.data.brush import load_frozen_dataset
from handwriting.data.cache import CachedStrokeDataset, affine_pair, build_cache
from handwriting.data.synthetic import SyntheticWriterGenerator
from handwriting.model import StrokeFlowIC
from handwriting.repr.abs_coords import (
    ChannelStats,
    decode_r1_abs,
    decode_r2_abs,
    encode_r1_abs,
    encode_r2_abs,
)
from handwriting.repr.metrics import chamfer_distance
from handwriting.repr.r1_arclength import resample_polyline
from handwriting.repr.r2_bezier import encode_r2, decode_r2
from handwriting.schema import CanonicalStrokeSample

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(d=32, depth=2, heads=2, style_width=16, max_ref_len=24, max_seq_len=192)
CODECS = {"r1_abs": (encode_r1_abs, decode_r1_abs, 2), "r2_abs": (encode_r2_abs, decode_r2_abs, 6)}


@pytest.fixture(scope="module", autouse=True)
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        yield
    torch.set_num_threads(threads)


def stats_for(name):
    dim = CODECS[name][-1]
    return ChannelStats(name, 0.95, np.linspace(-0.1, 0.1, dim), np.linspace(1.2, 0.25, dim))


@pytest.mark.parametrize("name", CODECS)
def test_absolute_roundtrip_and_local_errors(name):
    encode, decode, dim = CODECS[name]
    stats = stats_for(name)
    sample = SyntheticWriterGenerator(1).generate("i. Brush 42!")
    z, ids = encode(sample, stats)
    assert z.dtype == np.float32 and z.shape == (len(ids), dim + 1)
    assert set(z[:, -1]) == {0, 1}
    points = decode(z, len(sample.text), stats)
    assert chamfer_distance(sample, points) < 0.006
    expected = resample_polyline(sample, 0.10)[0] if dim == 2 else decode_r2(encode_r2(sample))
    np.testing.assert_allclose(points, expected, atol=2e-6)
    z[1, 0] += 5
    changed = decode(z, len(sample.text), stats)
    assert not np.allclose(changed, points)
    np.testing.assert_array_equal(changed[20:], points[20:])
    if dim == 2:
        fine, _ = encode(sample, stats, step=0.05)
        assert len(fine) > len(z)
        np.testing.assert_allclose(
            decode(fine, len(sample.text), stats), resample_polyline(sample)[0], atol=2e-6
        )


@pytest.mark.parametrize("name", CODECS)
def test_dots_forced_boundary_and_empty(name):
    encode, decode, dim = CODECS[name]
    stats = stats_for(name)
    for n in [0, 1, 3]:
        sample = CanonicalStrokeSample(
            "w", "s", "...", np.array([[0, 1, 0, 1], [0, 1, 0, 1], [2, 1, 0, 1]])[:n]
        )
        seq, ids = encode(sample, stats)
        assert (ids == -1).all()
        if n:
            if dim == 6:
                assert (seq[:, 2:6] == 0).all()
                seq[0, -1] = 0
            else:
                seq[-1, -1] = 0
        np.testing.assert_allclose(decode(seq, 3, stats), sample.geometry, atol=1e-6)


def test_degenerate_draw_and_threshold():
    stats = ChannelStats("r2_abs", 0, np.zeros(6), np.ones(6))
    seq = np.zeros((3, 7))
    seq[1, -1] = 0.5
    seq[2, 0] = 1
    seq[2, -1] = 0.51
    np.testing.assert_array_equal(decode_r2_abs(seq, 0, stats), [[0, 0, 0], [0, 0, 1], [1, 0, 1]])


@pytest.fixture(params=CODECS)
def cache(request, tmp_path):
    name = request.param
    samples = []
    for seed in range(4):
        writer = SyntheticWriterGenerator(seed)
        samples.extend(writer.generate(text) for text in ("ink.", "gate", "Hi", "Brush", "writer"))
    splits = dict(train=["synthetic-0", "synthetic-1", "synthetic-2"], val=["synthetic-3"], test=[])
    samples[-1].points[:, 0] *= 100
    stats = build_cache(samples, splits, tmp_path, name)
    ds = CachedStrokeDataset(tmp_path, splits=splits)
    np.testing.assert_array_equal(ds.stats.mean, stats.mean)
    np.testing.assert_array_equal(ds.stats.std, stats.std)
    with pytest.raises(ValueError, match="split"):
        CachedStrokeDataset(tmp_path, splits=dict(train=splits["val"]))
    return ds, samples


def test_train_only_normalization_and_index(cache):
    ds, samples = cache
    stats = ds.stats
    assert stats.w_bar == pytest.approx(
        np.mean([np.ptp(s.points[:, 0]) / len(s.text) for s in samples[:15]])
    )
    assert stats.std.dtype == np.float32 and (stats.std > 1e-4).all()
    rows = ds[:15]
    assert ds[rows[0].writer_id, rows[0].sample_id] is rows[0]
    assert rows[0].moments.shape == (4,)
    z = np.concatenate([stats.normalize(r.geom, r.pen) for r in rows])
    valid = np.ones_like(z[:, :-1], bool)
    valid[z[:, -1] == 1, 2:] = False
    stats.assert_normalized(z[:, :-1], valid)
    for i, keep in enumerate(valid.T):
        assert abs(z[keep, i].mean()) < 0.05
        assert abs(z[keep, i].std() - 1) < 0.1
    with pytest.raises(AssertionError):
        stats.assert_normalized(z[:, :-1] + 1, valid)
    if z.shape[1] == 7:
        for row in rows:
            assert (row.geom[row.pen == 1, 2:] == 0).all()
            assert np.abs(row.geom[:, 2:]).max() <= 2.5


def test_cached_affine_matches_transformed_ink(cache):
    ds, _ = cache
    stats = ds.stats
    decode = CODECS[stats.representation][1]
    matrix = np.array([[1.1, np.tan(np.deg2rad(9))], [0, 0.87]])
    before = ds[0].geom.copy()
    refs, target = affine_pair(ds[:2], ds[2], slant=9, sx=1.1, sy=0.87)
    for a, b in zip(ds[:3], [*refs, target], strict=True):

        def points(row):
            return decode(stats.normalize(row.geom, row.pen), len(row.text), stats)

        expected = points(a)
        expected[:, :2] = expected[:, :2] @ matrix.T
        np.testing.assert_allclose(points(b), expected, atol=3e-6)
        np.testing.assert_array_equal(a.char_ids, b.char_ids)
    np.testing.assert_array_equal(ds[0].geom, before)


@pytest.mark.parametrize("static_reference", [False, True])
def test_cached_forward_rope_and_gradients(cache, static_reference):
    ds, samples = cache
    name = ds.stats.representation
    model = StrokeFlowIC(
        representation=name, stats=ds.stats, static_reference=static_reference, **SMALL
    )
    assert model.flow_dim == CODECS[name][-1] and model.pen is not None
    assert model.timestep_sampling == "logit_normal"
    model.eval()
    batch = model.prepare_cached_batch([(ds[:2], ds[2]), (ds[2:4], ds[4])])
    raw = model.prepare_batch([(samples[:2], samples[2]), (samples[2:4], samples[4])])
    torch.testing.assert_close(batch.target, raw.target, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(batch.ref, raw.ref, atol=3e-6, rtol=1e-5)
    assert batch.ref.size(1) == 24 and batch.target.size(1) <= 168
    angles = []
    hook = model.blocks[0].attn.register_forward_pre_hook(
        lambda _, inputs: angles.append(inputs[2][1])
    )
    terms = model.train().loss(batch)
    hook.remove()
    assert (angles[0][:, :, 0] == 0).all()
    target_start = 0 if static_reference else 24
    assert (angles[0][:, :, target_start] == 0).all()
    assert angles[0][:, :, target_start + 1].abs().sum() > 0
    assert "position" not in terms and ("flow_shape" in terms) == (name == "r2_abs")
    assert all(torch.isfinite(t) for t in terms.values())
    assert terms["flow_pos"] > 0 and terms["flow_blind_ratio"] > 0 and terms["smooth"] > 0
    torch.testing.assert_close(
        terms["loss"], terms["flow"] + terms["pen"] + terms["duration"] + 0.5 * terms["smooth"]
    )
    terms["loss"].backward()
    assert model.seg_embed.weight.grad.abs().sum() > 0 and model.pen.weight.grad.abs().sum() > 0
    clone = StrokeFlowIC(
        representation=name, stats=stats_for(name), static_reference=static_reference, **SMALL
    )
    clone.load_state_dict(model.state_dict())
    np.testing.assert_array_equal(clone.stats.std, ds.stats.std)
    generated = clone.eval().sample(samples[:2], "ink", nfe=3, cfg_text=1.2, cfg_style=0.5)
    assert np.isfinite(generated.points).all() and generated.points[-1, -1] == 1


def test_masked_shape_and_blind_predictor():
    model = StrokeFlowIC(representation="r2_abs", stats=stats_for("r2_abs"), **SMALL)
    pen = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    mask = torch.tensor([[True, True, True, False]])
    x1 = torch.ones(1, 4, 6)
    error = torch.ones_like(x1)
    error[:, 0, 2:] = 1000
    error[:, 2, 2:] = 1000
    error[:, 3] = 1000
    error[:, 1, 2:] = 2
    terms = model._flow_terms(error, x1, torch.tensor([[[0.5]]]), mask, pen)
    assert terms["flow_pos"] == 1 and terms["flow_shape"] == 4
    assert terms["flow"] == pytest.approx(22 / 10)
    assert terms["flow_blind_ratio"] == pytest.approx(22 / 40)
    pen.fill_(1)
    assert model._flow_terms(error, x1, torch.zeros(1, 1, 1), mask, pen)["flow_shape"] == 0


@pytest.mark.parametrize("name", CODECS)
def test_pen_down_smoothness(name):
    model = StrokeFlowIC(representation=name, stats=stats_for(name), **SMALL)
    pen = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    mask = torch.tensor([[True, True, True, False]])
    pred = torch.zeros(1, 4, 2)
    pred[0, :, 0] = torch.tensor([0.0, 1.0, 3.0, 100.0])
    smooth = model._smoothness(pred, torch.zeros_like(pred), torch.tensor([[[0.25]]]), mask, pen)
    assert smooth == pytest.approx(0.25 * 1.2**2 * (1 if name == "r2_abs" else 4))


def test_independent_conditioning_and_guidance(monkeypatch):
    writer = SyntheticWriterGenerator(9)
    ref = writer.generate("it")
    model = StrokeFlowIC(
        representation="r1_abs",
        stats=stats_for("r1_abs"),
        text_drop_prob=1,
        style_drop_prob=0,
        timestep_sampling="uniform",
        **SMALL,
    )
    batch = model.prompt([[ref]], ["i"])
    ctx, _, _ = model.condition(batch, dropout=True)
    assert ctx.valid.any() and not ctx.track.any()
    model.text_drop_prob, model.style_drop_prob = 0, 1
    ctx, _, _ = model.condition(batch, dropout=True)
    assert not ctx.valid.any() and not ctx.style.any() and ctx.track.any()
    sizes = []

    def field(x, t, ctx, mask):
        sizes.append(len(x))
        value = ctx.track.any((1, 2)).float() * 2 + ctx.valid.any(1).float() * 3
        return value[:, None, None].expand_as(x), torch.ones_like(mask, dtype=x.dtype)

    monkeypatch.setattr(model, "forward", field)
    model.eval()
    torch.manual_seed(3)
    plain = model._sample_tokens(batch, None, nfe=1, cfg_text=1, cfg_style=1)
    torch.manual_seed(3)
    guided = model._sample_tokens(batch, None, nfe=1, cfg_text=2, cfg_style=3)
    assert sizes == [1, 3]
    torch.testing.assert_close(guided[:, :2] - plain[:, :2], torch.full_like(plain[:, :2], 8))


@pytest.mark.parametrize("name", CODECS)
def test_two_step_cache_cli(tmp_path, name):
    splits = _fixture_files(tmp_path)
    _, lookup, _ = load_frozen_dataset(tmp_path / "fixture")
    build_cache(
        lookup.values(),
        splits,
        tmp_path / "cache" / name,
        name,
        workers=2 if name == "r2_abs" else 1,
    )
    config = dict(
        extends=str(ROOT / f"configs/exp_002_{name}.yaml"),
        model_args=SMALL,
        batch_size=2,
        micro_batch_size=1,
        audit_every=1,
        sampling=dict(nfe=2),
    )
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(config))
    common = [
        "--config",
        str(path),
        "--cache-dir",
        "cache",
        "--data-dir",
        "fixture",
        "--eval-dir",
        "scorers",
        "--device",
        "cpu",
    ]
    if name == "r2_abs":
        script = "gate0_overfit"
        args = ["--steps", "2", "--samples", "4", "--batch-size", "2", "--nfe", "2"]
        output = tmp_path / "outputs/gate0_r2_abs"
    else:
        script = "run_experiment"
        args = [
            "--max-steps",
            "2",
            "--eval-k",
            "1",
            "--max-eval-writers",
            "1",
            "--max-targets-per-writer",
            "1",
            "--cfg-text",
            "1.2",
            "--cfg-style",
            "0.7",
            "--no-ledger",
        ]
        output = tmp_path / "outputs/exp_002_r1_abs"
    result = subprocess.run(
        [sys.executable, str(ROOT / f"scripts/{script}.py"), *common, *args],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1"),
        check=True,
        capture_output=True,
        text=True,
    )
    metrics = json.loads((output / "metrics.json").read_text())
    assert np.isfinite([metrics["cer_overall"], metrics["writer_cos_sim"]]).all()
    assert "flow_blind_ratio" in result.stdout
    if name == "r2_abs":
        assert metrics["steps"] == 2 and metrics["queries"] == 4
        assert metrics["passed"] == (
            metrics["flow_blind_ratio"] < 0.15 and metrics["cer_overall"] < 0.15
        )
        assert "Gate 0" in result.stdout
    else:
        assert (output / "audit_000001.png").exists()
        assert (output / "audit_000002.json").exists()
    with Image.open(output / "audit_grid.png") as grid:
        grid.verify()


def test_fixed_prompt_and_space_durations():
    writer = SyntheticWriterGenerator(3)
    refs = [writer.generate("cat"), writer.generate("dog")]
    model = StrokeFlowIC(
        representation="r2_abs", stats=stats_for("r2_abs"), random_ref_window=False, **SMALL
    )
    batch = model.prompt([refs[:1]], ["a b"])
    again = model.eval().prompt([refs[:1]], ["a b"])
    torch.testing.assert_close(batch.ref, again.ref)
    multi = model.prompt([refs], ["a b"])
    for i, ref in enumerate(refs):
        encoded, _ = encode_r2_abs(ref, model.stats)
        torch.testing.assert_close(
            multi.ref[0, i * 12 : (i + 1) * 12], torch.from_numpy(encoded[:12])
        )
    with torch.no_grad():
        model.duration.out.weight.zero_()
        model.duration.out.bias.fill_(np.log(4))
    ctx, _, _ = model.condition(batch)
    assert ctx.track.size(1) == 8
    # A randomly cropped prompt must still be a contiguous window of the K words.
    model.train()
    model.random_ref_window = True
    whole = torch.cat([torch.from_numpy(encode_r2_abs(r, model.stats)[0]) for r in refs])
    window = model.prompt([refs], ["a b"]).ref[0]
    assert any(
        torch.equal(whole[i : i + len(window)], window) for i in range(len(whole) - len(window) + 1)
    )


def test_zero_draw_loss_and_padding_invariance():
    dots = CanonicalStrokeSample("w", "dots", "..", [[0, 1, 0, 1], [0.5, 1, 0, 1]])
    ref = SyntheticWriterGenerator(1).generate("it")
    model = StrokeFlowIC(representation="r2_abs", stats=stats_for("r2_abs"), **SMALL).eval()
    batch = model.prepare_batch([([ref], dots)])
    terms = model.loss(batch)
    assert terms["smooth"] == 0 and terms["flow_shape"] == 0
    assert torch.isfinite(terms["loss"])
    batch = model.prepare_batch([([ref], dots), ([ref], ref)])
    torch.manual_seed(81)
    original = model.loss(batch)
    batch.target[~batch.mask] = 431
    batch.target[..., 2:6][batch.target[..., -1] == 1] = 999
    torch.manual_seed(81)
    changed = model.loss(batch)
    for key in original:
        torch.testing.assert_close(original[key], changed[key])
