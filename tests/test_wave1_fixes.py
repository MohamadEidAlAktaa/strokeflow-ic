"""Wave 1 architecture and offline checkpoint-to-sweep regression tests."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import yaml
from test_models import SMALL, _fixture_files
from torch.nn import functional as F

import modal_runner
import run_experiment as runner
from handwriting.data.brush import load_frozen_dataset
from handwriting.data.cache import build_cache
from handwriting.data.synthetic import SyntheticWriterGenerator
from handwriting.eval.online_htr import CharVocab
from handwriting.model import FactorizedStyleEncoder, StrokeFlowIC
from handwriting.model.dit import prefix_attention_mask
from handwriting.model.style_encoder import supcon_loss
from handwriting.repr.abs_coords import ChannelStats
from handwriting.repr.metrics import moment_vector

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ARMS = (
    "w1_base",
    "w2_clean_bce",
    "w3_r1_abs",
    "w4_static_ref",
    "w5_synth_pretrain",
    "w6_kshot_lora",
)


@pytest.fixture(scope="module", autouse=True)
def small_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(712)
        yield
    torch.set_num_threads(threads)


def pairs():
    for i in (0, 1, 2, 0):
        writer = SyntheticWriterGenerator(i)
        yield [writer.generate("a" if i else "it")], writer.generate("la" if i else "i")


def model_for(mode="joint_fm", **options):
    return StrokeFlowIC(
        **SMALL,
        representation="r2_abs",
        stats=ChannelStats("r2_abs", 1, [0] * 6, [1] * 6),
        pen_mode=mode,
        prefix_lm_mask=True,
        timestep_sampling="uniform",
        **options,
    )


def test_style_neck_arcface_and_supcon():
    encoder = FactorizedStyleEncoder(d=16, style_dim=128, bn_neck=True, num_train_writers=3)
    inputs = torch.randn(4, 15, 3)
    mask = torch.arange(15)[None] < torch.tensor([[12], [15], [8], [7]])
    labels = torch.tensor([0, 1, 0, 2])
    assert encoder.pool_norm.num_features == 32 and not encoder.emb_norm.affine
    first, moments, features = encoder(inputs, mask)
    assert first.shape == (4, 128) and (features[~mask] == 0).all()
    torch.testing.assert_close(moments, encoder.moments(F.normalize(first)))
    second = encoder(torch.randn_like(inputs), mask)[0]
    cosine = F.normalize(first) @ F.normalize(encoder.classifier.weight).T
    for step, margin in [(0, 0), (250, 0.125), (500, 0.25), (750, 0.25)]:
        logits = encoder.arcface_logits(first, labels, step)
        expected = cosine.clone()
        index = torch.arange(4), labels
        expected[index] = (cosine[index].acos() + margin).cos()
        torch.testing.assert_close(logits, expected * 24)
    contrastive = supcon_loss(first, second, labels)
    torch.testing.assert_close(contrastive, supcon_loss(second, first, labels))
    assert torch.isfinite(contrastive)
    gradients = torch.autograd.grad(contrastive, (first, second), retain_graph=True)
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in gradients)
    (contrastive + F.cross_entropy(logits, labels)).backward()
    for layer in (encoder.classifier, encoder.style, encoder.pool):
        assert layer.weight.grad.isfinite().all() and layer.weight.grad.abs().sum() > 0
    tracked = encoder.emb_norm.num_batches_tracked.item()
    assert encoder(inputs[:1], mask[:1])[0].isfinite().all()
    assert encoder.emb_norm.num_batches_tracked == tracked
    encoder.eval()
    alone = encoder(inputs[:1], mask[:1])[0]
    together = encoder(inputs.masked_fill(~mask[..., None], 500), mask)[0]
    torch.testing.assert_close(alone, together[:1], atol=1e-6, rtol=1e-5)
    assert not encoder(inputs, torch.zeros_like(mask))[0].any()


def test_prefix_mask_and_clean_time_at_every_block():
    model = model_for().eval()
    batch = model.prepare_batch(pairs())
    ctx = model.condition(batch)[0]
    r = ctx.prefix.size(1)
    allowed = prefix_attention_mask(ctx.valid, batch.mask)
    assert allowed.dtype == torch.bool
    assert allowed.shape == (4, 1, r + batch.mask.size(1), r + batch.mask.size(1))
    assert not allowed[:, :, :r, r:].any()
    assert torch.equal(allowed[:, 0, 0, :r], ctx.valid)
    assert torch.equal(allowed[:, 0, -1], torch.cat((ctx.valid, batch.mask), 1))
    # Open the residual gates so identity blocks cannot make the isolation test pass.
    torch.nn.init.normal_(model.modulate.weight, std=0.1)
    hidden, angles = [], []
    model.time_embed.register_forward_pre_hook(lambda m, args: angles.append(args[0]))
    for block in model.blocks:
        block.register_forward_hook(lambda m, args, out: hidden.append(out.detach()))
    x = torch.randn_like(batch.target)
    time = torch.full((4,), 0.25)
    baseline = model(x, time, ctx, batch.mask)[0]
    model(10 * x, time, ctx, batch.mask)
    model(x, time + 0.5, ctx, batch.mask)
    expected = torch.cat((model.time_freq.cos(), model.time_freq.sin()))
    torch.testing.assert_close(angles[0][:, 0], expected.expand(4, -1))
    assert not torch.equal(angles[0][:, 0], angles[0][:, 1])
    for a, b, c in zip(hidden[:2], hidden[2:4], hidden[4:], strict=True):
        assert torch.equal(a[:, :r], b[:, :r]) and torch.equal(a[:, :r], c[:, :r])
        assert not torch.equal(a[:, r:], b[:, r:])
    ctx.prefix = ctx.prefix + torch.randn_like(ctx.prefix)
    assert not torch.allclose(model(x, time, ctx, batch.mask)[0], baseline)


@pytest.mark.parametrize("mode", ["joint_fm", "clean_bce"])
def test_pen_flow_loss_and_clean_decode(monkeypatch, mode):
    joint = mode == "joint_fm"
    model = model_for(mode, aux_pen_bce=joint).eval()
    batch = model.prepare_batch(pairs())
    target = model._flow_target(batch.target)
    if joint:
        assert model.lambda_p == 3 and model.noise_eps == 0
        assert torch.equal(target[..., -1], 2 * batch.target[..., -1] - 1)
        assert set(target[..., -1].unique().tolist()) == {-1, 1}
    else:
        assert target.size(-1) == model.flow_dim == 6
    times = []

    def zero_field(x, t, ctx, mask):
        times.append(t)
        return torch.zeros_like(x), torch.zeros_like(mask, dtype=x.dtype)

    monkeypatch.setattr(model, "forward", zero_field)
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    terms = model.loss(batch)
    weight = times[0].squeeze(-1).square().expand_as(batch.mask)
    expected = weight[batch.mask].mean() * math.log(2)
    torch.testing.assert_close(terms["aux_pen_bce" if joint else "pen"], expected)
    if joint:
        assert terms["pen"] == 1
        torch.testing.assert_close(
            terms["loss"], terms["flow"] + 3 + terms["duration"] + 0.5 * terms["smooth"] + expected
        )
    prompt = model.prompt([next(pairs())[0]], ["it"])
    times.clear()

    def decode_field(x, t, ctx, mask):
        times.append(t.item())
        if joint:
            final = torch.zeros_like(x)
            final[:, :3, -1] = torch.tensor([-1, 0, 1])
            return final - x, torch.full_like(x[..., 0], 100)
        p = torch.full_like(x[..., 0], 0.01)
        if t.item() == 1:
            assert torch.equal(x, torch.zeros_like(x))
            p[:, :3] = torch.tensor([0.01, 0.08, 0.1])
        return -x, p.logit()

    monkeypatch.setattr(model, "forward", decode_field)
    decoded = model._sample_tokens(prompt, None, nfe=1, solver="euler")
    assert times == ([0] if joint else [0, 1])
    assert decoded[:3, -1].tolist() == [0, 0, 1]
    if not joint:
        model.pen_threshold = 0.2
        assert not model._sample_tokens(prompt, None, nfe=1)[:, -1].any()


def test_style_losses_survive_full_cfg_dropout_and_backpropagate():
    model = model_for(
        bn_neck=True,
        style_dim=128,
        num_train_writers=3,
        writer_id_loss_weight=0.5,
        supcon_loss_weight=0.2,
        moment_loss_weight=0.3,
        both_drop_prob=1,
        text_drop_prob=0,
        style_drop_prob=0,
    )
    batch = model.prepare_batch(pairs())
    assert batch.writer_ids.tolist() == [0, 1, 2, 0]
    ctx, _, _ = model.condition(batch, dropout=True)
    assert not ctx.track.any() and not ctx.style.any() and not ctx.valid.any()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        terms = model.loss(batch, step=500)
    assert 0 <= terms["style_train_top1"] <= 1 and terms["supcon"] > 0
    expected = (
        terms["flow"]
        + 3 * terms["pen"]
        + terms["duration"]
        + 0.5 * terms["smooth"]
        + 0.5 * terms["writer_id"]
        + 0.2 * terms["supcon"]
        + 0.3 * (terms["moment"] + terms["moment_x1"])
    )
    torch.testing.assert_close(terms["loss"], expected)
    grad = torch.autograd.grad(terms["moment_x1"], model.velocity.weight, retain_graph=True)[0]
    assert grad.abs().sum() > 0
    terms["loss"].backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)


def test_raw_lifts_precede_guardrails(monkeypatch):
    model = model_for().eval()
    with torch.no_grad():
        model.duration.out.weight.zero_()
        model.duration.out.bias.fill_(math.log(4))

    def straight(batch, reference):
        model.condition(batch, reference=reference)
        tokens = torch.zeros(8, 7)
        tokens[6:, 0] = 10
        return tokens

    monkeypatch.setattr(model, "_sample_tokens", straight)
    refs = next(pairs())[0]
    raw = model.sample(refs, "a b")
    guarded = model.sample(refs, "a b", decode_guardrails=True)
    assert raw.meta["lift_rate_raw"] == guarded.meta["lift_rate_raw"] == 0
    assert raw.points[:, 3].sum() == 1 and guarded.points[:, 3].sum() == 3
    assert moment_vector(guarded)[2] > moment_vector(raw)[2]


def test_wave_matrix_and_cpu_checkpoint_sweep(tmp_path, monkeypatch, capsys):
    splits = _fixture_files(tmp_path)
    _, lookup, _ = load_frozen_dataset(tmp_path / "fixture")
    for name in ("r1_abs", "r2_abs"):
        build_cache(lookup.values(), splits, tmp_path / "cache" / name, name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    checkpoint = Path("checkpoints/w1_base/model.pt")
    for arm in ARMS:
        path = CONFIGS / f"{arm}.yaml"
        cfg = runner.parse_args(["--config", str(path), "--device", "cpu"])
        opts = cfg["model_args"]
        assert cfg["exp_id"] == arm and cfg["max_steps"] == 8000
        assert cfg["batch_size"] == 64 and cfg["micro_batch_size"] == (32 if arm == ARMS[2] else 64)
        assert opts["representation"] == ("r1_abs" if arm == ARMS[2] else "r2_abs")
        assert opts["pen_mode"] == ("clean_bce" if arm == ARMS[1] else "joint_fm")
        assert opts["prefix_lm_mask"] == (arm != ARMS[3])
        assert opts["static_reference"] == (arm == ARMS[3])
        assert opts["style_dim"] == 128 and opts["num_train_writers"] == 135
        assert not cfg["sampling"]["decode_guardrails"]
        assert cfg["pretrain_synthetic_steps"] == (2000 if arm == ARMS[4] else 0)
        overrides = dict(
            extends=str(path),
            model_args=SMALL,
            data_dir="fixture",
            eval_dir="scorers",
            cache_dir="cache",
            max_steps=2,
            batch_size=4,
            micro_batch_size=2,
            train_k=1,
            eval_k=1,
            pretrain_synthetic_writers=2,
        )
        args = [
            "run_experiment.py",
            "--device",
            "cpu",
            "--config",
            "smoke.yaml",
            "--eval-nfe",
            "1",
            "--max-targets-per-writer",
            "1",
            "--no-ledger",
        ]
        if arm == ARMS[5]:
            assert cfg["sweep_k"] == [1, 3, 5, 10, 25] and cfg["tta_steps"] == 100
            # Explicit CLI evaluation must work even without W6's volume defaults.
            overrides.update(sweep_k=[1, 3], tta_steps=1, eval_only=False, init_checkpoint=None)
            args.extend(["--eval-only", "--init-checkpoint", str(checkpoint)])
            before = checkpoint.read_bytes()
            monkeypatch.setattr(runner, "train", MagicMock(side_effect=AssertionError))
            monkeypatch.setattr(runner, "CachedPairs", MagicMock(side_effect=AssertionError))
        else:
            assert cfg["cfg_sweep"] == [[1.5, 1], [1.5, 2], [1.5, 3]]
            if arm == ARMS[3]:
                # A static prefix has different parameters, so cannot reuse W1.
                model = StrokeFlowIC(
                    CharVocab(lookup.values()),
                    stats=ChannelStats.load("cache/r2_abs/stats.json"),
                    **(opts | SMALL),
                )
                with pytest.raises(RuntimeError, match="state_dict"):
                    runner.load_initial_weights(
                        model,
                        dict(
                            init_checkpoint=str(checkpoint),
                            split_hash=splits["split_hash"],
                            model="strokeflow_ic",
                        ),
                    )
            if arm == ARMS[4]:
                args.extend(["--init-checkpoint", str(checkpoint)])
        Path("smoke.yaml").write_text(yaml.safe_dump(overrides))
        monkeypatch.setattr(sys, "argv", args)
        runner.main()
        log = capsys.readouterr().out
        rows = [json.loads(line) for line in log.splitlines() if line.startswith("{")]
        metrics = json.loads(Path(f"outputs/{arm}/metrics.json").read_text())
        assert metrics == rows[-1]
        assert 0 <= metrics["lift_rate_gen"] <= 1
        assert 0 <= metrics["lift_rate_raw"] == metrics["lift_rate@x1"] <= 1
        assert metrics["decode_guardrails"] == 0
        if arm == ARMS[5]:
            assert checkpoint.read_bytes() == before
            assert metrics["train_time_s"] == 0 and not Path(f"checkpoints/{arm}").exists()
            assert len(rows) == 1
            for k in (1, 3):
                assert metrics[f"k{k}_icl_adaptation_time_s"] == 0
                assert metrics[f"k{k}_lora_adaptation_time_s"] > 0
        else:
            assert len(rows) == 3
            assert all("style_train_top1" in row for row in rows[:-1])
            assert (rows[0]["phase"] == "synthetic") == (arm == ARMS[4])
            assert rows[1]["phase"] == "brush"
            assert "cfg_1.5_3_lift_rate_raw" in metrics


def test_kill_rule_checks_non_log_step(monkeypatch):
    cfg = runner.parse_args(
        [
            "--config",
            str(CONFIGS / "w1_base.yaml"),
            "--kill-step",
            "2",
            "--min-style-top1",
            "0.85",
            "--device",
            "cpu",
        ]
    )
    cfg.update(max_steps=4, batch_size=2, micro_batch_size=1, cache_dir=None)
    model = model_for(num_train_writers=3, writer_id_loss_weight=0.5)
    pair = next(pairs())
    source = SimpleNamespace(draw=lambda *_: pair)

    def wrong_class(style, *args):
        return torch.tensor([[0.0, 1.0, 0.0]])

    monkeypatch.setattr(model.style_encoder, "arcface_logits", wrong_class)
    history = []
    with pytest.raises(RuntimeError, match="style kill rule at step 2"):
        runner.train(model, source, cfg, on_log=lambda step, row: history.append(step))
    assert history == [1, 2]


def test_offline_modal_checkpoint_passthrough(tmp_path, monkeypatch):
    # Replace all volume, process and dispatch operations before using the entrypoint.
    worker = modal_runner.run_experiment_remote.get_raw_f()
    data = tmp_path / modal_runner.INPUTS[0]
    data.mkdir(parents=True)
    (data / "splits.json").write_text(json.dumps(dict(split_hash=modal_runner.split_hash())))
    monkeypatch.setattr(modal_runner, "MOUNT", tmp_path)
    monkeypatch.setattr(modal_runner, "vol", MagicMock())
    monkeypatch.setattr(modal_runner, "save_result", MagicMock())
    monkeypatch.setattr(modal_runner, "print_comparison", MagicMock())
    checkpoint = "/vol/runs/w1_base/checkpoints/w1_base/model.pt"
    commands = []

    def fake_run(cmd, **kwargs):
        args = runner.parse_args(cmd[3:])
        commands.append(args)
        out = Path(args["output_root"]) / "outputs" / args["exp_id"]
        out.mkdir(parents=True)
        for name in modal_runner.ARTIFACTS:
            (out / name).write_bytes(b"{}")

    monkeypatch.setattr(modal_runner, "subprocess", SimpleNamespace(run=fake_run))
    monkeypatch.setattr(
        modal_runner,
        "run_experiment_remote",
        SimpleNamespace(starmap=lambda jobs, **kw: [worker(*job) for job in jobs]),
    )
    modal_runner.main(
        configs="configs/w1_base.yaml",
        exp_suffix="_offline_test",
        skip_sync=True,
        append_ledger=False,
        eval_only=True,
        init_checkpoint=checkpoint,
    )
    assert len(commands) == 1 and commands[0]["eval_only"]
    assert commands[0]["init_checkpoint"] == checkpoint


def test_eval_only_requires_checkpoint():
    with pytest.raises(SystemExit):
        runner.parse_args(["--config", str(CONFIGS / "w1_base.yaml"), "--eval-only"])


@pytest.mark.parametrize(
    "mode,scales", [("joint_fm", (1, 1)), ("clean_bce", (1.5, 1.5)), ("joint_fm", (1.5, 2))]
)
def test_batched_cfg_matches_independent_variable_length_queries(mode, scales):
    model = model_for(mode).eval()
    torch.nn.init.normal_(model.modulate.weight, std=0.1)
    refs = next(pairs())[0]
    texts = ["i", "la a"]
    options = dict(nfe=3, cfg_text=scales[0], cfg_style=scales[1], decode_guardrails=True)
    torch.manual_seed(12)
    grouped = model.sample_many(refs, texts, **options)
    torch.manual_seed(12)
    for text, sample in zip(texts, grouped, strict=True):
        single = model.sample(refs, text, **options)
        assert single.meta == sample.meta
        torch.testing.assert_close(
            torch.from_numpy(sample.points), torch.from_numpy(single.points), atol=2e-5, rtol=1e-5
        )
