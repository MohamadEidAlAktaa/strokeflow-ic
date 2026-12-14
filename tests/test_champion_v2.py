"""Offline numerical, training, checkpoint and ingestion tests for Champion v2."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from xml.etree import ElementTree

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from test_models import ROOT, SMALL, _fixture_files

import modal_runner
import run_experiment as runner
import synthesize_from_sample as synth
from handwriting.data.brush import load_frozen_dataset
from handwriting.data.cache import build_cache
from handwriting.data.synthetic import SyntheticWriterGenerator
from handwriting.eval.online_htr import OnlineCTCHTR
from handwriting.eval.renderer import render_appearance
from handwriting.eval.suite import writer_bootstrap_cis
from handwriting.ingest import AppearanceProfile, ingest_reference
from handwriting.ingest.pdf_extract import create_synthetic_stylus_pdf
from handwriting.model import LoRALinear, StrokeFlowIC, adapt_writer_lora
from handwriting.model.conditioning import encode
from handwriting.repr.abs_coords import ChannelStats
from handwriting.repr.metrics import moment_vector


@pytest.fixture(scope="module", autouse=True)
def small_cpu_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(523)
        yield
    torch.set_num_threads(threads)


def model_for(**overrides):
    args = dict(**SMALL, representation="r2_abs", pen_mode="joint_fm")
    return StrokeFlowIC(
        stats=ChannelStats("r2_abs", 1, [0] * 6, [1] * 6), **(args | overrides)
    ).eval()


@pytest.fixture
def refs():
    writer = SyntheticWriterGenerator(8)
    return [writer.generate(text) for text in ("it", "ink", "test")]


@pytest.mark.parametrize("nfe", [1, 2, 5, 6])
def test_heun_corrector_and_odd_euler_fallback(monkeypatch, refs, nfe):
    model = model_for()
    batch = model.prompt([refs], ["abc"])
    calls = []

    def field(x, t, ctx, mask):
        calls.append((x.clone(), t.item()))
        return x + t.item(), None

    monkeypatch.setattr(model, "forward", field)
    actual = model._sample_tokens(batch, None, nfe=nfe, solver="heun")
    assert len(calls) == nfe
    state = calls[0][0]
    for i in range(0, nfe, 2):
        t = i / nfe
        assert calls[i][1] == pytest.approx(t)
        torch.testing.assert_close(calls[i][0], state)
        v1 = state + t
        if i + 1 == nfe:
            state = state + v1 / nfe
        else:
            predicted = state + v1 * (2 / nfe)
            torch.testing.assert_close(calls[i + 1][0], predicted)
            assert calls[i + 1][1] == pytest.approx((i + 2) / nfe)
            state = state + (v1 + predicted + (i + 2) / nfe) / nfe
    torch.testing.assert_close(actual[:, :-1], state[0, :, :-1])


@pytest.mark.parametrize("text_scale", [1.0, 1.5, 2.5])
def test_interval_at_each_heun_evaluation(monkeypatch, refs, text_scale):
    model = model_for()
    batch = model.prompt([refs], ["it"])
    calls = []

    def field(x, t, ctx, mask):
        calls.append((x[0].clone(), round(t[0].item(), 2), len(x)))
        v = torch.zeros_like(x)
        v[..., 0] = ctx.track.any((1, 2))[:, None]
        v[..., 1] = ctx.valid.any(1)[:, None]
        return v, None

    monkeypatch.setattr(model, "forward", field)
    result = model._sample_tokens(
        batch,
        None,
        solver="heun",
        nfe=10,
        cfg_style=2.5,
        cfg_text=text_scale,
        style_cfg_interval=(0.2, 0.8),
    )
    assert [t for _, t, _ in calls] == [0, 0.2, 0.2, 0.4, 0.4, 0.6, 0.6, 0.8, 0.8, 1]
    for i in range(0, 10, 2):
        start, t, _ = calls[i]
        predictor, end, _ = calls[i + 1]
        for _, time, size in calls[i : i + 2]:
            if time < 0.2 or time > 0.8:
                assert size == (1 if text_scale == 1 else 2)

        def velocity(time):
            return torch.tensor([text_scale, 2.5 if 0.2 <= time <= 0.8 else 1.0])

        torch.testing.assert_close(predictor[0, :2], start[0, :2] + 0.2 * velocity(t))
        final = result if i == 8 else calls[i + 2][0]
        torch.testing.assert_close(final[0, :2], start[0, :2] + 0.1 * (velocity(t) + velocity(end)))
    with pytest.raises(ValueError, match="interval"):
        model._sample_tokens(batch, None, style_cfg_interval=(0.8, 0.1))


def test_signed_pen_threshold(monkeypatch, refs):
    model = model_for(pen_threshold=-0.25)

    def field(x, *args):
        end = torch.zeros_like(x)
        end[0, :3, -1] = torch.tensor([-0.5, 0, 0.5])
        return end - x, None

    monkeypatch.setattr(model, "forward", field)
    batch = model.prompt([refs], ["it"])
    assert model._sample_tokens(batch, None, nfe=1)[:3, -1].tolist() == [0, 1, 1]
    assert model._sample_tokens(batch, None, nfe=1, pen_threshold=0.25)[:3, -1].tolist() == [
        0,
        0,
        1,
    ]
    assert model_for().pen_threshold == 0


@pytest.mark.parametrize("k", [10, 25])
def test_prefix_reallocates_short_phrases_and_pools_all_ink(k):
    model = model_for(max_ref_len=60, random_ref_window=False)
    writer = SyntheticWriterGenerator(7)
    refs = [writer.generate(c) for c in ("." + "abcdefghijklmnopqrstuvwxyz"[: k - 1])]
    batch = model.prompt([refs], ["ab"])
    assert batch.ref.shape[1] == batch.ref_mask.sum() == 60
    assert set(batch.ref_ids.flatten().tolist()) == {model.vocab.ids[s.text] for s in refs}
    full = torch.cat([encode(s, model.representation, model.stats)[0] for s in refs])
    torch.testing.assert_close(batch.full_ref[0], full)
    style, _, features = model.style_encoder(full[None], batch.full_ref_mask)
    pooled, _, local = model.encode_prompt(batch)
    torch.testing.assert_close(pooled, style)
    torch.testing.assert_close(local[0], features[0, batch.prefix_indices[0]])
    torch.testing.assert_close(batch.ref, model.train().prompt([refs], ["ab"]).ref)


def test_ema_warmup_and_restoration_on_exception():
    model = torch.nn.Linear(2, 2)
    ema = runner.EMA(model, 0.999)
    first = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(2)
    ema.update(0)
    torch.testing.assert_close(ema.shadow["weight"], first + 1.8)
    ema.update(10000)
    with pytest.raises(RuntimeError, match="interrupt"), ema.average_parameters():
        torch.testing.assert_close(model.weight, first + 1.8002)
        raise RuntimeError("interrupt")
    torch.testing.assert_close(model.weight, first + 2)


@pytest.mark.parametrize("k", [1, 3])
def test_rank_eight_prior_gradient_and_restore(monkeypatch, refs, k):
    model = model_for()
    original = model.blocks[0].attn.qkv

    def zero_loss(batch):
        return {"loss": model.blocks[0].attn.qkv.A.sum() * 0}

    monkeypatch.setattr(model, "loss", zero_loss)

    def check_step(optimizer):
        assert optimizer.param_groups[0]["weight_decay"] == 0
        for param in optimizer.param_groups[0]["params"]:
            torch.testing.assert_close(param.grad, 2 * 0.01 / k * param)

    monkeypatch.setattr(torch.optim.Adam, "step", check_step)
    with adapt_writer_lora(model, refs[:k], steps=1, rank=8, prior_weight=0.01):
        adapter = model.blocks[0].attn.qkv
        assert isinstance(adapter, LoRALinear) and adapter.A.shape[0] == adapter.B.shape[1] == 8
    assert model.blocks[0].attn.qkv is original


def test_bootstrap_resamples_clusters_and_weights_by_characters():
    writers = ["a", "a", "b"]
    counts = np.array([[[1, 1], [0, 1]], [[0, 6], [1, 2]], [[0, 9], [0, 0]]])
    args = writers, counts, [0, 1, 1], [0.3, 0.5, 0.9], [1, 3, 8]
    ci = writer_bootstrap_cis(*args)
    assert ci == writer_bootstrap_cis(*args, n_boot=1000, seed=42)
    # Even in the lowest-scoring draw both queries from writer A travel together.
    assert ci == pytest.approx(
        dict(
            cer_overall_ci_lo=0,
            cer_overall_ci_hi=0.2,
            cer_unseen_ci_lo=0,
            cer_unseen_ci_hi=1 / 3,
            writer_top1_ci_lo=0.5,
            writer_top1_ci_hi=1,
            writer_cos_sim_ci_lo=0.4,
            writer_cos_sim_ci_hi=0.9,
            moment_err_slant_ci_lo=2,
            moment_err_slant_ci_hi=8,
        )
    )
    assert all(type(v) is float for v in ci.values())


def test_oracle_track_bypasses_predictor_and_preserves_zero_counts(monkeypatch, refs):
    model = model_for(alignment="hard")
    monkeypatch.setattr(model.duration, "forward", MagicMock(side_effect=AssertionError))

    def check(ctx, lengths):
        assert lengths == [5, 6]
        for row, text in enumerate(["aabbb", "abbccc"]):
            encoded = model.embedding(torch.tensor(model.vocab.encode(text)))
            torch.testing.assert_close(ctx.track[row, : len(text), :-2], encoded)
        return torch.zeros(2, 6, 7)

    monkeypatch.setattr(model, "_integrate", check)
    model.sample_many(refs, ["a b", "abc"], oracle_durations=[[2, 0, 3], [1, 2, 3]])


def test_widened_factors_and_lazy_pool():
    profiles = [SyntheticWriterGenerator(i, widened_style=True).theta for i in range(256)]
    assert {p.join_mode for p in profiles} == {"none", "partial", "full"}
    for attr, lo, hi in [
        ("slant_deg", -24, 24),
        ("aspect", 0.65, 1.45),
        ("spacing", -0.08, 0.35),
        ("curvature_gain", 0.6, 1.6),
        ("x_height_ratio", 0.75, 1.3),
    ]:
        values = [getattr(p, attr) for p in profiles]
        assert lo <= min(values) < lo + 0.05 * (hi - lo)
        assert hi - 0.05 * (hi - lo) < max(values) <= hi
    cfg = runner.parse_args(["--config", str(ROOT / "configs/champ_v2_static.yaml")])
    dataset = SimpleNamespace(stats=model_for().stats, step=0.1, eps=0.02)
    pairs = runner.synthetic_pairs([SimpleNamespace(text="it")], dataset, cfg, 256)
    assert not pairs.cache
    refs, target = pairs.draw(True, 0)
    assert len(pairs.cache) == 1 and len(refs) == 5
    assert all(r.writer_id == target.writer_id and r.sample_id != target.sample_id for r in refs)
    group, _ = next(iter(pairs.cache.values()))
    assert len(group) == 6


def test_wave_two_config_inheritance():
    static, prefix, kshot = [
        runner.parse_args(["--config", str(ROOT / f"configs/champ_v2_{arm}.yaml")])
        for arm in ("static", "prefix", "kshot_lora8")
    ]
    for cfg in (static, prefix, kshot):
        assert cfg["model_args"]["boundary_jitter"] == 0.1
        assert cfg["model_args"]["representation"] == "r2_abs"
        assert cfg["model_args"]["pen_mode"] == "joint_fm"
        assert cfg["ema_decay"] == 0.999 and cfg["oracle_duration_diag"]
        assert cfg["character_dropout"] and cfg["widened_synthetic_style"]
        assert cfg["pretrain_synthetic_writers"] == 2000
        assert cfg["sampling"] == dict(
            solver="heun",
            nfe=40,
            cfg_text=1.5,
            cfg_style=2.5,
            style_cfg_interval=[0.2, 0.8],
            decode_guardrails=False,
        )
    assert (
        static["cfg_sweep"] == prefix["cfg_sweep"] == [[1.5, 1.5], [1.5, 2.5], [1.5, 3], [2, 2.5]]
    )
    assert static["model_args"]["static_reference"] and not static["model_args"]["prefix_lm_mask"]
    assert prefix["model_args"]["prefix_lm_mask"] and not prefix["model_args"]["static_reference"]
    assert (static["max_steps"], static["pretrain_synthetic_steps"]) == (12000, 3000)
    assert (prefix["max_steps"], prefix["pretrain_synthetic_steps"]) == (8000, 2000)
    assert kshot["eval_only"] and kshot["sweep_k"] == [1, 3, 5, 10, 25] and not kshot["cfg_sweep"]
    assert [kshot["tta_" + k] for k in ("rank", "steps", "lr", "prior_weight")] == [
        8,
        200,
        0.001,
        0.05,
    ]


@pytest.mark.parametrize("arm", ["static", "prefix"])
def test_two_step_ema_checkpoint_and_kshot_override(arm, tmp_path, monkeypatch):
    splits = _fixture_files(tmp_path)
    _, lookup, manifests = load_frozen_dataset(tmp_path / "fixture")
    build_cache(lookup.values(), splits, tmp_path / "cache/r2_abs", "r2_abs")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))

    def run(name, extra, *args):
        cfg = dict(
            extends=str(ROOT / f"configs/champ_v2_{name}.yaml"),
            data_dir="fixture",
            cache_dir="cache",
            eval_dir="scorers",
            eval_k=1,
            max_targets_per_writer=1,
            max_eval_writers=1,
            **extra,
        )
        Path("run.yaml").write_text(yaml.safe_dump(cfg))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_experiment.py",
                "--config",
                "run.yaml",
                "--device",
                "cpu",
                "--eval-nfe",
                "2",
                "--no-ledger",
                *args,
            ],
        )
        runner.main()
        return json.loads(Path(f"outputs/champ_v2_{name}/metrics.json").read_text())

    metrics = run(
        arm,
        dict(
            model_args=SMALL | {"num_train_writers": 2},
            max_steps=2,
            audit_every=1,
            batch_size=6,
            micro_batch_size=3,
            train_k=1,
            cfg_sweep=[],
        ),
    )
    assert metrics["oracle_dur_cer_overall"] >= 0
    assert metrics["cer_overall_ci_lo"] == metrics["cer_overall_ci_hi"] == metrics["cer_overall"]
    refs, targets = runner.evaluation_groups(
        manifests["val"],
        splits["val"],
        lookup,
        1,
        dict(max_eval_writers=1, max_targets_per_writer=1),
    )[0]
    assert metrics["real_gt_slant_err"] == pytest.approx(
        abs(moment_vector(refs[0])[0] - moment_vector(targets[0])[0])
    )
    path = Path(f"checkpoints/champ_v2_{arm}/model.pt")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    raw, ema = saved["state_dict"], saved["ema_state_dict"]
    key = "velocity.weight"
    assert not torch.equal(raw[key], ema[key])
    assert ema["style_encoder.classifier.weight"].shape[0] == 2
    assert ema["style_encoder.emb_norm.num_batches_tracked"] == 8
    model, _ = synth.load_generator(path, "cpu")
    assert torch.equal(model.velocity.weight, ema[key])
    cfg = saved["config"] | {"init_checkpoint": str(path)}
    runner.load_initial_weights(model, cfg)
    assert torch.equal(model.velocity.weight, raw[key])
    runner.load_initial_weights(model, cfg | {"eval_only": True})
    assert torch.equal(model.velocity.weight, ema[key])
    # Only the temporary fixture uses a test split. The real frozen test is never evaluated.
    result = run(
        "kshot_lora8",
        dict(sweep_k=[1, 3], tta_steps=1),
        "--init-checkpoint",
        str(path),
        "--split",
        "test",
    )
    assert "oracle_dur_cer_overall" not in result and "real_gt_slant_err" not in result
    assert result["k3_lora_adaptation_time_s"] > 0 and result["k3_icl_adaptation_time_s"] == 0
    assert math.isfinite(result["k1_lora_writer_cos_sim_ci_hi"])
    assert not Path("checkpoints/champ_v2_kshot_lora8").exists()


def test_offline_selected_checkpoint_and_guidance(monkeypatch):
    jobs = []

    def collect(items, **kwargs):
        jobs.extend(items)
        return [(job[1], {}, {}) for job in items]

    monkeypatch.setattr(modal_runner, "run_experiment_remote", SimpleNamespace(starmap=collect))
    monkeypatch.setattr(modal_runner, "sync_data", MagicMock(side_effect=AssertionError))
    monkeypatch.setattr(modal_runner, "save_result", MagicMock())
    monkeypatch.setattr(modal_runner, "print_comparison", MagicMock())
    path = "/vol/runs/champ_v2_prefix/checkpoints/champ_v2_prefix/model.pt"
    modal_runner.main(
        configs="configs/champ_v2_kshot_lora8.yaml",
        exp_suffix="_offline",
        split="test",
        init_checkpoint=path,
        cfg_text=2.0,
        cfg_style=2.5,
        pen_threshold=-0.1,
        skip_sync=True,
        append_ledger=False,
    )
    assert jobs[0][4:7] == ("test", path, True)
    assert jobs[0][-1] == dict(cfg_text=2.0, cfg_style=2.5, pen_threshold=-0.1)


@pytest.mark.parametrize("kind", ["filled_polygon", "stroked", "photo"])
def test_synthesize_cli_real_files(tmp_path, kind, monkeypatch, capsys):
    sample = SyntheticWriterGenerator(42, join_mode="none").generate("hello")
    if kind == "photo":
        source = tmp_path / "ink.png"
        pixels = render_appearance(
            sample, AppearanceProfile(0.07, 0.2, (14, 45, 155)), height=180, pad=22
        )
        Image.fromarray(pixels).save(source)
    else:
        source = tmp_path / "ink.pdf"
        sample.points[:, 2] = np.linspace(0.012, 0.025, len(sample.points))
        create_synthetic_stylus_pdf(sample, source, mode=kind)
    lines, profile = ingest_reference(source, transcript="hello")
    assert len(lines) == 1 and lines[0].source == ("photo" if kind == "photo" else "pdf")
    model = model_for(static_reference=True)
    args = dict(**SMALL, representation="r2_abs", pen_mode="joint_fm", static_reference=True)
    torch.save(
        dict(
            config=dict(model_args=args, sampling=dict(nfe=2, solver="heun")),
            tokens=model.vocab.tokens,
            state_dict=model.state_dict(),
        ),
        tmp_path / "model.pt",
    )
    htr = OnlineCTCHTR(model.vocab)
    torch.save(dict(tokens=htr.vocab.tokens, state_dict=htr.state_dict()), tmp_path / "htr.pt")
    aligned = []
    align = synth.align_reference

    def record(*args, **kw):
        ref = align(*args, **kw)
        aligned.append(ref)
        return ref

    monkeypatch.setattr(synth, "align_reference", record)
    out = tmp_path / "demo"
    synth.main(
        [
            "--reference",
            str(source),
            "--ref-text",
            "hello",
            "--target-text",
            "ink pen\nhand",
            "--checkpoint",
            str(tmp_path / "model.pt"),
            "--htr-checkpoint",
            str(tmp_path / "htr.pt"),
            "--out-dir",
            str(out),
            "--device",
            "cpu",
            "--line-width",
            "4",
            "--adapt-steps",
            "0" if kind == "stroked" else "1",
            "--adapt-rank",
            "8",
        ]
    )
    assert set(aligned[0].char_ids) == set(range(5))
    assert "3 synthesized lines" in capsys.readouterr().out
    svg = ElementTree.parse(out / "synthesized.svg").getroot()
    color = "rgb(%d,%d,%d)" % profile.ink_rgb
    assert any(el.get("stroke") == color or el.get("fill") == color for el in svg)
    assert all(not el.tag.endswith("image") for el in svg)
    with Image.open(out / "synthesized_appearance.png") as im:
        assert im.size == (int(svg.get("width")), int(svg.get("height")))
        assert im.mode == "RGB" and np.min(im) < 190
        if kind == "photo":
            pixels = np.asarray(im).astype(int)
            assert (pixels[:, :, 2] - pixels[:, :, 0]).max() > 80
    with Image.open(out / "comparison.png") as preview:
        assert preview.width >= 800
        preview.verify()
