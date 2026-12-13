"""Synthetic, CPU-sized regression tests for the Fable generators and runner."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from handwriting.data.brush import load_frozen_dataset, save_processed_dataset
from handwriting.data.splits import build_frozen_splits, build_kshot_eval_manifest
from handwriting.data.synthetic import SyntheticWriterGenerator
from handwriting.eval.online_htr import CharVocab, OnlineCTCHTR
from handwriting.eval.writer_id import OnlineWriterEncoder
from handwriting.model import (
    CharDurationPredictor,
    FactorizedStyleEncoder,
    LoRALinear,
    MDNBaseline,
    StrokeFlowIC,
    adapt_writer_lora,
    build_alignment_track,
    compute_char_durations,
)
from handwriting.model.conditioning import align_reference
from handwriting.repr.r2_bezier import (
    continuous_to_r2,
    decode_r2,
    encode_r2,
    encode_r2_with_chars,
    r2_to_continuous,
)
from handwriting.schema import CanonicalStrokeSample

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(d=32, depth=2, heads=2, style_width=16, max_seq_len=128, max_ref_len=48)


@pytest.fixture(autouse=True, scope="module")
def small_cpu_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        yield
    torch.set_num_threads(threads)


@pytest.fixture
def words():
    writer = SyntheticWriterGenerator(seed=2)
    return [writer.generate(s) for s in ("la", "i", "it")]


def test_r2_labels_original_spans_and_unaligned():
    points = [[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 1], [4, 0, 0, 1]]
    sample = CanonicalStrokeSample("w", "s", "ab", points, [0, 1, 1, 1, 0, -1])
    tokens, ids = encode_r2_with_chars(sample)
    np.testing.assert_array_equal(tokens, encode_r2(sample))
    np.testing.assert_array_equal(ids, [0, 1, -1])
    assert (encode_r2_with_chars(replace(sample, char_ids=None))[1] == -1).all()
    empty = np.empty((0, 3))
    assert encode_r2_with_chars(empty)[1].shape == (0,)
    assert continuous_to_r2(r2_to_continuous(encode_r2(empty))).shape == (0, 6)


def test_r2_projection_crosses_pi_and_repairs_invalid_samples():
    tokens = np.array([[0, 0, 0, 0, np.pi - 1e-4, 1], [-1, 0, 0.3, 0.3, -np.pi + 1e-4, 0]])
    x = r2_to_continuous(tokens)
    np.testing.assert_allclose(continuous_to_r2(x), tokens, atol=1e-6)
    mid = x.mean(0, keepdims=True)
    assert abs(continuous_to_r2(mid)[0, 4]) == pytest.approx(np.pi)
    x[0, 2:] = [-1, -1, 0, 0, -1]
    x[1, -1] = 0.6
    repaired = continuous_to_r2(x, move_thresh=0.6)
    np.testing.assert_array_equal(repaired[:, 5], [1, 0])
    assert (repaired[0, 2:5] == 0).all()
    assert np.isfinite(decode_r2(repaired)).all()


@pytest.mark.parametrize("width", [3, 7])
def test_masked_style_and_duration(width):
    encoder = FactorizedStyleEncoder(width)
    x = torch.randn(3, 11, width)
    mask = torch.arange(11)[None] < torch.tensor([[11], [6], [0]])
    style, moments, features = encoder(x, mask)
    assert style.shape == (3, 32) and moments.shape == (3, 4) and features.shape == (3, 11, 256)
    assert torch.isfinite(style).all() and (features[~mask] == 0).all()
    torch.testing.assert_close(style, encoder(x.masked_fill(~mask[..., None], 99), mask)[0])
    ids = torch.tensor([[2, 3], [3, 0], [0, 0]])
    predictor = CharDurationPredictor(5)
    log_dur = predictor(ids, style)
    assert log_dur.shape == ids.shape
    counts = compute_char_durations([[0, 0, 1, -1], [0, 0, -1, -1], [-1] * 4], 2)
    torch.testing.assert_close(counts, torch.tensor([[2.0, 1.0], [2.0, 0.0], [0.0, 0.0]]))
    loss = predictor.loss(log_dur, counts, ids != 0)
    torch.testing.assert_close(loss, (log_dur - counts.clamp_min(1).log()).abs()[ids != 0].mean())
    (loss + moments.square().mean()).backward()
    assert encoder.pool.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["soft_gaussian", "hard", "none"])
def test_alignment_modes_padding_and_jitter(mode):
    ids = torch.tensor([[1, 2, 3], [1, 0, 0]])
    durations = torch.tensor([[2, 3, 1], [4, 0, 0]])
    q, phase = build_alignment_track(ids, durations, 6, mode)
    assert q.shape == (2, 6, 3) and phase.shape == (2, 6, 1 if mode == "none" else 2)
    torch.testing.assert_close(q.sum(-1), torch.tensor([[1.0] * 6, [1.0] * 4 + [0.0] * 2]))
    torch.testing.assert_close(phase[0, :, 0], torch.arange(6) / 6)
    assert (phase >= 0).all() and (phase <= 1).all()
    assert (q[1, :, 1:] == 0).all()
    if mode == "hard":
        assert q[0].argmax(-1).tolist() == [0, 0, 1, 1, 1, 2]
        assert phase[0, :, 1].tolist() == pytest.approx([0.25, 0.75, 1 / 6, 0.5, 5 / 6, 0.5])
    elif mode == "none":
        torch.testing.assert_close(q[0], torch.full((6, 3), 1 / 3))
    else:
        expected = torch.tensor([-0.5 * 0.5**2, -0.5 * 2**2, -0.5 * 10**2]).softmax(0)
        torch.testing.assert_close(q[0, 0], expected)
        jittered, _ = build_alignment_track(ids, durations, 6, boundary_jitter=0.15)
        assert not torch.allclose(jittered, q)
        torch.testing.assert_close(jittered.sum(-1), q.sum(-1))


def _check_gradients(model, batch):
    terms = model.loss(batch)
    assert all(v.ndim == 0 and torch.isfinite(v) for v in terms.values())
    terms["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.duration.out.weight.grad.abs().sum() > 0
    return terms


def _check_sample(sample):
    assert isinstance(sample, CanonicalStrokeSample) and sample.text == "it"
    assert np.isfinite(sample.points).all() and sample.points[-1, 3] == 1
    assert (sample.points[:, 2] == 0).all()


def test_mdn_teacher_forcing_and_sampling(words):
    model = MDNBaseline(hidden=48, style_width=16)
    batch = model.prepare_batch([(words[:2], words[2]), (words[:1], words[1])])
    model.eval()
    params, _ = model(batch)
    assert params[0].shape == (*batch.mask.shape, 20)
    # The distribution for a step never sees the step itself.
    changed = batch.target.clone()
    changed[:, 3] += 1
    other, _ = model(replace(batch, target=changed))
    torch.testing.assert_close(params[0][:, :4], other[0][:, :4])
    assert not torch.allclose(params[0][:, 4], other[0][:, 4])
    assert "nll" in _check_gradients(model.train(), batch)
    _check_sample(model.sample(words, "it"))


@pytest.mark.parametrize("representation", ["r1", "r2"])
@pytest.mark.parametrize("pen_mode", ["dequantize", "factorized"])
def test_strokeflow_loss_and_sampling(words, representation, pen_mode):
    model = StrokeFlowIC(
        representation=representation,
        pen_mode=pen_mode,
        moment_loss_weight=0.1,
        var_reg_weight=0.01,
        **SMALL,
    )
    batch = model.prepare_batch([(words[:2], words[2]), (words[:1], words[1])])
    ctx, _, _ = model.condition(batch)
    assert ctx.prefix.size(1) <= 48 and ctx.prefix.size(1) + ctx.track.size(1) <= 128
    noise = torch.randn(*batch.mask.shape, model.flow_dim)
    v, p = model(noise, torch.rand(2), ctx, batch.mask)
    assert v.shape == noise.shape
    assert (p is None) == (pen_mode == "dequantize")
    terms = _check_gradients(model, batch)
    expected = (
        terms["flow"]
        + 5 * terms["pen"]
        + 0.1 * terms["position"]
        + terms["duration"]
        + 0.1 * terms["moment"]
        + 0.01 * terms["variance"]
    )
    torch.testing.assert_close(terms["loss"], expected)
    assert model.modulate.weight.grad.abs().sum() > 0
    assert model.style_encoder.moments.weight.grad.abs().sum() > 0
    if model.pen:
        assert model.pen.weight.grad.abs().sum() > 0
    for solver, scale in [("euler", 1.0), ("midpoint", 1.5)]:
        _check_sample(model.eval().sample(words, "it", nfe=3, solver=solver, cfg_scale=scale))


@pytest.mark.parametrize("alignment", ["hard", "none"])
def test_condition_dropout_and_sequence_cap(words, alignment):
    model = StrokeFlowIC(alignment=alignment, cond_drop_prob=1, **(SMALL | dict(max_seq_len=18)))
    batch = model.prepare_batch([(words[:1], words[2])])
    ctx, _, _ = model.condition(batch, dropout=True)
    assert not ctx.valid.any() and not ctx.track.any() and not ctx.style.any()
    assert ctx.prefix.size(1) + ctx.track.size(1) == 18
    _check_gradients(model, batch)


def test_ctc_prompt_fallback_and_alignment(words):
    sample = replace(words[0], char_ids=None)
    htr = OnlineCTCHTR(CharVocab(words)).eval()
    assert align_reference(sample, htr, confidence=1.0) is sample
    aligned = align_reference(sample, htr, confidence=0)
    assert set(aligned.char_ids) == {0, 1} and np.all(np.diff(aligned.char_ids) >= 0)
    assert sample.char_ids is None


@pytest.mark.parametrize("k", [1, 3])
def test_lora_adaptation_and_exact_restore(words, k):
    linear = torch.nn.Linear(12, 32)
    x = torch.randn(3, 12)
    adapter = LoRALinear(linear)
    assert adapter.A.size(0) == 4 and torch.equal(adapter(x), linear(x))
    model = StrokeFlowIC(representation="r2", **SMALL)
    # A trained model has open residual gates, unlike AdaLN-Zero at initialization.
    optimizer = torch.optim.Adam(model.parameters())
    model.loss(model.prepare_batch([(words[:2], words[2])]))["loss"].backward()
    optimizer.step()
    model.duration.requires_grad_(False)
    original = {k: v.clone() for k, v in model.state_dict().items()}
    flags = {p: p.requires_grad for p in model.parameters()}
    with pytest.raises(RuntimeError, match="interrupt"):
        with adapt_writer_lora(model, words[:k], steps=2) as adapted:
            assert adapted is model and not model.training
            assert all(
                name.endswith((".A", ".B"))
                for name, p in model.named_parameters()
                if p.requires_grad
            )
            assert model.blocks[0].attn.qkv.B.abs().sum() > 0
            _check_sample(model.sample(words[:k], "it", nfe=1))
            raise RuntimeError("interrupt")
    assert model.training and flags == {p: p.requires_grad for p in model.parameters()}
    assert model.state_dict().keys() == original.keys()
    for name, value in model.state_dict().items():
        assert torch.equal(original[name], value)


def _fixture_files(tmp_path):
    data = tmp_path / "fixture"
    models = tmp_path / "scorers"
    models.mkdir()
    samples = []
    for seed in range(6):
        writer = SyntheticWriterGenerator(seed=seed)
        samples.extend(writer.generate(t) for t in ("it", "ia", "al", "la"))
    save_processed_dataset(samples, data)
    splits = build_frozen_splits(samples, train_frac=1 / 3, val_frac=1 / 3, ks=[1, 3])
    (data / "splits.json").write_text(json.dumps(splits))
    val = build_kshot_eval_manifest(samples, splits["val"], ks=[1, 3])
    (data / "val_kshot_manifest.json").write_text(json.dumps(val))
    vocab = CharVocab(samples)
    for name, net, meta in [
        ("htr", OnlineCTCHTR(vocab), dict(tokens=vocab.tokens)),
        (
            "writer",
            OnlineWriterEncoder(2),
            dict(writer_ids={w: i for i, w in enumerate(splits["train"])}),
        ),
    ]:
        torch.save(
            dict(state_dict=net.state_dict(), split_hash=splits["split_hash"], **meta),
            models / f"{name}.pt",
        )
    return splits


def test_reject_corrupt_frozen_split(tmp_path):
    splits = _fixture_files(tmp_path)
    splits["test"].reverse()
    (tmp_path / "fixture/splits.json").write_text(json.dumps(splits))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_frozen_dataset(tmp_path / "fixture")


@pytest.mark.parametrize("arm", ["001", "002_r2", "006_synth", "008"])
def test_two_step_experiment_cli(tmp_path, arm):
    splits = _fixture_files(tmp_path)
    options = dict(hidden=32, style_width=16) if arm == "001" else SMALL
    config = dict(
        extends=str(ROOT / f"configs/exp_{arm}.yaml"),
        data_dir="fixture",
        eval_dir="scorers",
        batch_size=2,
        micro_batch_size=1,
        model_args=options,
    )
    if arm != "001":
        config.update(sampling=dict(nfe=2))
    if arm == "008":
        config.update(sweep_k=[1, 3], eval_k=3, tta_steps=1)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config))
    cli = [
        sys.executable,
        str(ROOT / "scripts/run_experiment.py"),
        "--config",
        str(path),
        "--device",
        "cpu",
        "--max-steps",
        "2",
        "--max-eval-writers",
        "2",
        "--max-targets-per-writer",
        "1",
        "--exp-id",
        "trial",
        "--no-ledger",
    ]
    if arm != "008":
        cli.extend(["--eval-k", "1"])
    if arm == "001":
        cli.extend(["--split", "test"])
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        MPLCONFIGDIR=str(tmp_path / "mpl"),
        XDG_CACHE_HOME=str(tmp_path / "cache"),
        OMP_NUM_THREADS="1",
    )
    result = subprocess.run(
        cli, cwd=tmp_path, env=env, check=True, stdout=subprocess.PIPE, text=True
    )
    if arm == "006_synth":
        assert '"synthetic"' in result.stdout and '"brush"' in result.stdout
    assert not (tmp_path / "experiments/ledger.jsonl").exists()
    output = tmp_path / "outputs/trial"
    run = torch.load(tmp_path / "checkpoints/trial/model.pt", map_location="cpu", weights_only=True)
    assert run["steps"] == 2 and run["split_hash"] == splits["split_hash"]
    assert run["config"]["split"] == ("test" if arm == "001" else "val")
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["queries"] == 2
    assert {
        "cer_seen",
        "cer_unseen",
        "cer_overall",
        "writer_cos_sim",
        "writer_top1",
        "writer_top5",
        "moment_err_aspect",
        "moment_err_slant",
        "moment_err_lift_ratio",
        "moment_err_baseline",
        "intra_writer_diversity_ratio",
        "unseen_to_seen_cer_ratio",
        "train_time_s",
        "infer_chars_per_sec",
    } <= metrics.keys()
    assert np.isfinite(list(metrics.values())).all() and metrics["infer_chars_per_sec"] > 0
    with Image.open(output / "audit_grid.png") as grid:
        assert grid.size == (2560, 552)
        grid.verify()
    if arm == "008":
        curve = json.loads((output / "adaptation_curve.json").read_text())
        assert [r["k"] for r in curve] == [1, 3]
        assert all(
            r["icl"]["adaptation_time_s"] == 0 < r["lora"]["adaptation_time_s"] for r in curve
        )
        with Image.open(output / "adaptation_curve.png") as plot:
            plot.verify()


@pytest.mark.parametrize("kind", ["dit", "mdn"])
def test_reusing_prompt_matches_separate_draws(words, kind):
    if kind == "dit":
        model = StrokeFlowIC(representation="r2", **SMALL)
        options = dict(nfe=2)
    else:
        model = MDNBaseline(hidden=32, style_width=16)
        options = dict(bias=1.0)
    model.eval()
    torch.manual_seed(91)
    draws = model.sample_many(words, ["i", "la"], **options)
    torch.manual_seed(91)
    for text, draw in zip(["i", "la"], draws):
        separate = model.sample(words, text, **options)
        np.testing.assert_allclose(draw.points, separate.points)
