"""Local coverage of CUDA precision, experiment variants and Modal orchestration."""

import inspect
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import modal
import pytest
import torch
import yaml
from PIL import Image
from test_models import _fixture_files

import modal_runner as runner
import run_experiment as experiment
from handwriting import runtime
from handwriting.data.augment import CharacterDropoutCurriculum
from handwriting.data.brush import load_frozen_dataset
from handwriting.data.cache import build_cache, fit_stroke
from handwriting.data.synthetic import SyntheticWriterGenerator
from handwriting.eval.online_htr import ctc_loss
from handwriting.model import StrokeFlowIC
from handwriting.repr.abs_coords import ChannelStats

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
ARMS = (
    "exp_002_r1",
    "exp_002_r2",
    "gate1_r2",
    "exp_003_deq",
    "exp_003_fact",
    "exp_004_hard",
    "exp_004_soft",
    "exp_004_none",
    "exp_005_on",
    "exp_005_off",
    "exp_006_synth",
    "exp_006_brush",
    "exp_007_on",
    "exp_007_off",
    "exp_008",
)


@pytest.fixture(scope="module", autouse=True)
def small_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("arm", ARMS)
def test_absolute_configs(arm):
    path = CONFIGS / f"{arm}_abs.yaml"
    cfg = experiment.read_config(path)
    args = cfg["model_args"]
    assert cfg["exp_id"] == path.stem
    assert cfg["max_steps"] == 3000 and cfg["amp_bf16"]
    assert args["representation"] == ("r1_abs" if arm == "exp_002_r1" else "r2_abs")
    assert args["timestep_sampling"] == "uniform"
    assert cfg["sampling"] == dict(nfe=40, solver="euler", cfg_text=1.5, cfg_style=1.5)
    assert args["pen_mode"] == ("dequantize" if arm == "exp_003_deq" else "factorized")
    assert args.get("alignment", "soft_gaussian") == {
        "exp_004_hard": "hard",
        "exp_004_none": "none",
    }.get(arm, "soft_gaussian")
    assert cfg["character_dropout"] == (arm == "exp_005_on")
    assert bool(cfg.get("pretrain_synthetic_steps")) == (arm == "exp_006_synth")
    assert bool(args.get("moment_loss_weight")) == (arm == "exp_007_on")
    assert bool(cfg.get("sweep_k")) == (arm == "exp_008")
    if arm == "gate1_r2":
        assert cfg["batch_size"] == cfg["micro_batch_size"] == 64
        assert cfg["lr"] == 0.0005 and cfg["audit_every"] == 500
        assert cfg["cfg_sweep"] == [[1, 1], [1.5, 1.5]]
    assert experiment.parse_args(["--config", str(path), "--device", "cuda"])["device"] == "cuda"


def test_device_and_sampling_overrides(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    cfg = experiment.parse_args(["--config", str(CONFIGS / "exp_001.yaml")])
    assert cfg["device"] == "cuda" and cfg["max_steps"] == 3000
    assert (cfg["batch_size"], cfg["micro_batch_size"]) == (32, 16)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runtime.default_device() == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert runtime.default_device() == "cpu"
    args = ["--config", str(CONFIGS / "gate1_r2_abs.yaml"), "--device", "cuda"]
    cfg = experiment.parse_args(
        args
        + [
            "--eval-nfe",
            "8",
            "--eval-cfg-text",
            "1.25",
            "--eval-cfg-style",
            "2",
            "--no-amp-bf16",
        ]
    )
    assert cfg["sampling"] == dict(nfe=8, solver="euler", cfg_text=1.25, cfg_style=2)
    assert not cfg["amp_bf16"] and "cfg_sweep" not in cfg
    with pytest.raises(SystemExit):
        experiment.parse_args(args + ["--eval-nfe", "0"])


def test_cuda_precision_and_timing(monkeypatch):
    cast, sync = MagicMock(), MagicMock()
    monkeypatch.setattr(torch, "autocast", cast)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    matmul = SimpleNamespace(allow_tf32=False)
    monkeypatch.setattr(torch.backends.cuda, "matmul", matmul)
    runtime.configure_device("cuda")
    assert matmul.allow_tf32
    with runtime.autocast("cuda", False), runtime.autocast("cpu"):
        cast.assert_not_called()
    with runtime.autocast("cuda", mps_dtype=torch.float16):
        cast.assert_called_once_with("cuda", dtype=torch.bfloat16)
    runtime.timestamp("cuda")
    sync.assert_called_once_with()


def test_bf16_forward_backward_and_ctc():
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    sample = SyntheticWriterGenerator(10).generate("it")
    model = StrokeFlowIC(
        representation="r2_abs",
        stats=ChannelStats("r2_abs", 1, [0] * 6, [1] * 6),
        d=32,
        depth=1,
        heads=2,
        style_width=16,
        max_seq_len=128,
        max_ref_len=32,
        static_reference=True,
    ).to(device)
    batch = model.prepare_batch([([sample], sample)])
    dtypes = {}

    def record(name):
        def hook(module, args, result):
            dtypes[name] = result.dtype

        return hook

    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.LayerNorm) or name in (
            "modulate",
            "velocity",
            "pen",
            "blocks.0.attn.qkv",
        ):
            layer.register_forward_hook(record(name))
    with torch.autocast(device, dtype=torch.bfloat16):
        loss = model.loss(batch)["loss"]
    assert dtypes.pop("blocks.0.attn.qkv") == torch.bfloat16
    assert {"modulate", "velocity", "pen"} <= dtypes.keys()
    assert set(dtypes.values()) == {torch.float32}
    loss.backward()
    assert torch.isfinite(model.velocity.weight.grad).all()
    x = torch.randn(1, 6, 4, device=device, requires_grad=True)
    ctc = ctc_loss(
        x.log_softmax(-1).bfloat16(), torch.tensor([1]), torch.tensor([6]), torch.tensor([1])
    )
    assert ctc.dtype == torch.float32 and ctc.device == x.device
    ctc.backward()
    assert torch.isfinite(x.grad).all()


def test_cached_dropout_preserves_alignment():
    writer = SyntheticWriterGenerator(17)
    ref = fit_stroke(writer.generate("abc"), "r2_abs", 1, 0.1, 0.02)
    target = writer.generate("b")
    [cropped], _ = CharacterDropoutCurriculum(fraction=1)([ref], target)
    assert ref.text == "abc" and cropped.text == "ac"
    assert set(cropped.char_ids) == {0, 1}
    assert cropped.pen[0] == cropped.pen[list(cropped.char_ids).index(1)] == 1


def test_cached_experiments_end_to_end(tmp_path, monkeypatch, capsys):
    splits = _fixture_files(tmp_path)
    _, lookup, _ = load_frozen_dataset(tmp_path / "fixture")
    build_cache(lookup.values(), splits, tmp_path / "cache/r2_abs", "r2_abs")
    monkeypatch.chdir(tmp_path)
    for arm in ("gate1_r2", "exp_005_on", "exp_006_synth"):
        exp_id = arm + "_abs"
        config = dict(
            extends=str(CONFIGS / f"{exp_id}.yaml"),
            data_dir="fixture",
            eval_dir="scorers",
            cache_dir="cache",
            batch_size=2,
            micro_batch_size=1,
            pretrain_synthetic_writers=2,
            train_k=1,
            eval_k=1,
            model_args=dict(
                d=32, depth=1, heads=2, style_width=16, max_seq_len=128, max_ref_len=32
            ),
        )
        Path("run.yaml").write_text(yaml.safe_dump(config))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_experiment.py",
                "--config",
                "run.yaml",
                "--device",
                "cpu",
                "--no-ledger",
                "--max-steps",
                "2",
                "--eval-nfe",
                "1",
                "--max-targets-per-writer",
                "1",
                "--output-root",
                str(tmp_path / "run"),
            ],
        )
        experiment.main()
        log = capsys.readouterr().out
        assert ('"phase": "synthetic"' in log) == (arm == "exp_006_synth")
        assert '"phase": "brush"' in log
        assert Path(f"run/checkpoints/{exp_id}/model.pt").is_file()
        metrics = json.loads(Path(f"run/outputs/{exp_id}/metrics.json").read_text())
        if arm == "gate1_r2":
            assert metrics["cfg_1_1_queries"] == metrics["queries"]
            assert metrics["cfg_1.5_1.5_cer_overall"] == metrics["cer_overall"]
    assert not Path("outputs").exists()


@pytest.fixture
def offline_modal(tmp_path, monkeypatch):
    # Only exercise local functions. Replace every volume operation before calling them.
    assert runner.app.name == "handwriting-research"
    assert isinstance(runner.vol, modal.Volume)
    assert isinstance(runner.run_experiment_remote, modal.Function)
    inspect.signature(modal.Function.starmap).bind(
        runner.run_experiment_remote, [], return_exceptions=True
    )
    inspect.signature(modal.Volume.batch_upload).bind(runner.vol, force=False)
    shutil.copytree(CONFIGS, tmp_path / "configs")
    (tmp_path / "experiments").mkdir()
    shutil.copy(ROOT / "experiments/brush_split_hash.json", tmp_path / "experiments")
    mount = tmp_path / "vol"
    for directory in runner.INPUTS:
        folder = mount / directory
        folder.mkdir(parents=True)
        (folder / "fixture").write_bytes(b"test")
    shutil.copy(
        tmp_path / "experiments/brush_split_hash.json", mount / runner.INPUTS[0] / "splits.json"
    )
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "MOUNT", mount)
    monkeypatch.setattr(runner, "vol", MagicMock())
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return mount


def test_sync_only_is_incremental(offline_modal, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", offline_modal)
    monkeypatch.setattr(runner, "run_experiment_remote", None)
    present = [SimpleNamespace(path="data/processed/brush/fixture", size=4)]
    runner.vol.listdir.return_value = present
    runner.main(sync_only=True)
    batch = runner.vol.batch_upload.return_value.__enter__.return_value
    assert batch.put_file.call_count == 3
    for call in batch.put_file.call_args_list:
        local, remote = call.args
        assert remote == "/" + local.relative_to(offline_modal).as_posix()
        present.append(SimpleNamespace(path=remote, size=local.stat().st_size))
    runner.main(sync_only=True)
    runner.vol.batch_upload.assert_called_once_with(force=False)


def test_offline_parallel_round_trip(offline_modal, monkeypatch, capsys):
    worker = runner.run_experiment_remote.get_raw_f()
    monkeypatch.chdir(runner.ROOT)

    def fake_train(cmd, *, cwd, check):
        assert check and cwd == runner.ROOT
        cfg = experiment.parse_args(cmd[3:])
        assert cfg["device"] == "cuda" and cfg["no_ledger"]
        assert ("--cache-dir" in cmd) == (cfg["model"] != "mdn_baseline")
        assert cfg["max_steps"] == 3 and cfg["max_targets_per_writer"] == 15
        cfg["split_hash"] = runner.split_hash()
        output = Path(cfg["output_root"]) / "outputs" / cfg["exp_id"]
        output.mkdir(parents=True)
        (output / "config.yaml").write_text(yaml.safe_dump(cfg))
        (output / "metrics.json").write_text(json.dumps(dict.fromkeys(runner.COLUMNS, 0.5)))
        png = Image.new("RGB", (2, 2))
        png.save(output / "audit_grid.png")
        if cfg.get("sweep_k"):
            png.save(output / "adaptation_curve.png")
            (output / "adaptation_curve.json").write_text(
                json.dumps([dict(k=k) for k in cfg["sweep_k"]])
            )

    def starmap(jobs, *, return_exceptions):
        assert len(jobs) == 2 and return_exceptions
        return [worker(*job) for job in jobs]

    monkeypatch.setattr(
        runner,
        "subprocess",
        SimpleNamespace(run=fake_train, check_output=lambda *a, **kw: "a" * 40),
    )
    monkeypatch.setattr(runner, "run_experiment_remote", SimpleNamespace(starmap=starmap))
    configs = "configs/exp_001.yaml,configs/exp_008_abs.yaml"
    runner.main(configs=configs, skip_sync=True, max_steps=3, exp_suffix="_test")
    assert runner.vol.commit.call_count == 2
    assert "| unseen/seen |" in capsys.readouterr().out
    rows = [json.loads(line) for line in Path("experiments/ledger.jsonl").read_text().splitlines()]
    assert [row["exp_id"] for row in rows] == ["exp_001_test", "exp_008_abs_test"]
    for row in rows:
        assert row["git_commit"] == "a" * 40 and row["split_hash"] == runner.split_hash()
        assert Path(row["config_path"]).exists() and Path(row["audit_grid_path"]).exists()
    assert Path("outputs/exp_008_abs_test/adaptation_curve.png").exists()
    with pytest.raises(ValueError, match="duplicate"):
        runner.main(configs=configs, skip_sync=True, exp_suffix="_test")
    with pytest.raises(ValueError, match="invalid metrics"):
        runner.save_result(
            "bad",
            {},
            {"config.yaml": b"{}", "audit_grid.png": b"", "metrics.json": b"{}"},
            {},
            "a" * 40,
        )
    assert not Path("outputs/bad").exists()
