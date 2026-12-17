"""Offline v3 cache, training, adaptation and warm-start coverage."""

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from test_modal_and_cuda import offline_modal as offline_modal
from test_models import ROOT, SMALL, _fixture_files

import modal_runner
import run_experiment as runner
from handwriting.data.brush import load_frozen_dataset
from handwriting.data.cache import CachedStroke, CachedStrokeDataset, build_cache, derender_noise
from handwriting.data.multi_corpus import (
    build_extra_cache,
    ink_strokes_to_sample,
    stitch_line_samples,
)
from handwriting.data.synthetic import SyntheticWriterGenerator
from handwriting.model import LoRALinear, StrokeFlowIC, adapt_writer_lora
from handwriting.model.lora_tta import _velocity_anchors
from handwriting.repr.abs_coords import ChannelStats


@pytest.fixture(scope="module", autouse=True)
def cpu_tests():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        yield
    torch.set_num_threads(threads)


def stats():
    return ChannelStats("r2_abs", 1.15, [0] * 6, [1] * 6)


def words(writer="iam_1"):
    path = [[2, 4], [3, 5], [5, 0], [8, 3], [9, 1]]
    samples = []
    for pos, text in enumerate(("it", "is", "a", "cat")):
        s = ink_strokes_to_sample([[], path, [[10, 4], [12, 0]]], text, writer, str(pos))
        s.meta.update(word_pos=pos, line_id="c04-110-01")
        samples.append(s)
    return samples


@pytest.mark.parametrize("channels", [2, 6])
def test_cached_noise(channels):
    geom = np.ones((5, channels), np.float32)
    pen = np.array([0, 0, 1, 0, 0], np.uint8)
    sample = CachedStroke(geom.copy(), pen.copy(), np.arange(5), "hello", "w", "a", np.zeros(4), 1)
    noisy = derender_noise(sample, random.Random(7), split_prob=0)
    assert np.all(noisy.geom[:, :2] != geom[:, :2])
    np.testing.assert_array_equal(noisy.pen, pen)
    assert np.all(noisy.geom[pen == 0, 2:] != geom[pen == 0, 2:])
    np.testing.assert_array_equal(noisy.geom[2, 2:], geom[2, 2:])
    split = derender_noise(sample, random.Random(7), split_prob=1, jitter_std=0, handle_noise=0)
    np.testing.assert_array_equal(split.pen, [0, 1, 1, 1, 0])
    assert not split.geom[[1, 3], 2:].any()
    np.testing.assert_array_equal(split.geom[:, :2], geom[:, :2])
    np.testing.assert_array_equal(sample.geom, geom)
    np.testing.assert_array_equal(sample.pen, pen)


def test_pixel_ink_and_stitch():
    assert ink_strokes_to_sample([[]], "a", "w", "1") is None
    assert ink_strokes_to_sample([[[0, 0]] * 511], "was", "w", "2") is None
    assert ink_strokes_to_sample([[[0, 0]] * 500], "a" * 10, "w", "3") is not None
    samples = words()
    first = samples[0]
    assert first.points.shape == (7, 4) and first.points[0, 1] < first.points[-1, 1]
    assert first.points[:, 3].tolist() == [0, 0, 0, 0, 1, 0, 1]
    assert stitch_line_samples([first, None]) == []
    before = [w.points.copy() for w in samples]
    for w in samples:
        w.char_ids = np.zeros(len(w.points), dtype=np.int32)
    lines = stitch_line_samples(samples[::-1], max_chars=5)
    assert [s.text for s in lines] == ["it is", "a cat"]
    line = lines[0]
    assert line.points[6, 3] == line.points[-1, 3] == 1
    assert line.points[7:, 0].min() - line.points[:7, 0].max() == pytest.approx(0.85)
    assert np.all(line.char_ids[7:] == 3)
    np.testing.assert_array_equal(line.points[7:, 1:], samples[1].points[:, 1:])
    for w, original in zip(samples, before):
        np.testing.assert_array_equal(w.points, original)
    with pytest.raises(ValueError, match="one writer"):
        stitch_line_samples([first, words("cvl_1")[0]])


def test_multi_corpus_and_curriculum(tmp_path):
    primary = tmp_path / "brush"
    splits = {"train": ["b"]}
    normalization = build_cache(words("b"), splits, primary, "r2_abs")
    ds = CachedStrokeDataset(primary, splits=splits)
    iam = words()
    iam += stitch_line_samples(iam[:2]) + words("iam_val")
    extra = build_extra_cache(iam, tmp_path / "iam", reference_stats=normalization)
    (extra / "splits.json").write_text(json.dumps({"train": ["iam_1"], "val": ["iam_val"]}))
    cvl = build_extra_cache(words("cvl_8"), tmp_path / "cvl", reference_stats=normalization)
    loaded = CachedStrokeDataset(extra)
    assert (extra / "meta.json").is_file() and len(loaded) == 9
    assert loaded[4].word_ids == ("0", "1")
    assert loaded.stats.w_bar == normalization.w_bar
    np.testing.assert_array_equal(loaded.stats.mean, normalization.mean)
    np.testing.assert_array_equal(loaded.stats.std, normalization.std)
    cfg = dict(
        seed=17,
        batch_size=8,
        character_dropout=False,
        train_k_min=1,
        train_k_max=3,
        extra_cache_dirs=[str(extra), str(cvl)],
        derender_noise_prob=0.35,
        finetune_only_primary_frac=0.15,
    )
    pairs = runner.CachedPairs(ds, splits, cfg, 256)
    assert pairs.train_writer_ids == ["b", "iam_1", "cvl_8"]
    for progress, expected in [(0, {"b", "iam_1", "cvl_8"}), (0.85, {"b", "iam_1"})]:
        draws = [pairs.draw(False, progress) for _ in range(150)]
        assert {len(refs) for refs, _ in draws} == {1, 2, 3}
        assert {target.writer_id for _, target in draws} == expected
        for refs, target in draws:
            for ref in refs:
                assert ref.writer_id == target.writer_id
                assert set(ref.word_ids or [ref.sample_id]).isdisjoint(
                    target.word_ids or [target.sample_id]
                )
    weighted = runner.CachedPairs(
        datasets=[ds, loaded],
        splits=splits,
        cfg=cfg | {"corpus_weights": [0, 1]},
        max_target_len=256,
    )
    assert {weighted.draw(False, 0)[1].writer_id for _ in range(20)} == {"iam_1"}
    with pytest.raises(ValueError, match="duplicate writer"):
        runner.CachedPairs([ds, loaded, loaded], splits, cfg, 256)
    loaded.stats.w_bar += 0.1
    with pytest.raises(ValueError, match="normalization"):
        runner.CachedPairs([ds, loaded], splits, cfg, 256)
    loaded.stats.save(extra / "stats.json")
    with pytest.raises(ValueError, match="normalization"):
        CachedStrokeDataset(extra)


def small_model(writers=0):
    return StrokeFlowIC(
        stats=stats(),
        representation="r2_abs",
        static_reference=True,
        num_train_writers=writers,
        **SMALL,
    )


def test_anchored_velocity_and_module_restoration():
    torch.manual_seed(17)
    model = small_model().eval()
    # Open the zero-initialized AdaLN gates to model a trained attention path.
    with torch.no_grad():
        model.modulate.bias.normal_(0, 0.5)
    writer = SyntheticWriterGenerator(8)
    refs = [writer.generate(t) for t in ("it", "ink", "test")]
    modules = dict(model.named_modules())
    flags = {p: p.requires_grad for p in model.parameters()}
    texts = ["hand", "ink"]
    drift = []
    for weight in (0.0, 0.5):
        torch.manual_seed(23)
        anchors = _velocity_anchors(model, refs, texts)
        with adapt_writer_lora(
            model,
            refs,
            steps=20,
            lr=0.01,
            prior_weight=0,
            target_modules=("ref_kv", "proj"),
            anchor_weight=weight,
            anchor_texts=texts,
        ):
            assert isinstance(model.ref_kv[1], LoRALinear)
            assert all(isinstance(b.attn.proj, LoRALinear) for b in model.blocks)
            assert model.blocks[0].attn.qkv is modules["blocks.0.attn.qkv"]
            drift.append(sum((model(*args)[0] - v).square().mean().item() for args, v in anchors))
        assert dict(model.named_modules()) == modules
        assert {p: p.requires_grad for p in model.parameters()} == flags
    assert 0 < drift[1] < drift[0]
    with pytest.raises(RuntimeError, match="interrupt"):
        with adapt_writer_lora(
            model, refs, steps=1, target_modules=("style_proj",), anchor_weight=0.5
        ):
            assert isinstance(model.style_proj, LoRALinear)
            raise RuntimeError("interrupt")
    assert dict(model.named_modules()) == modules


def test_strict_classifier_resize():
    old, new = small_model(2), small_model(5)
    head = new.style_encoder.classifier.weight.detach().clone()
    cfg = dict(model="strokeflow_ic", split_hash="same")
    saved = dict(tokens=old.vocab.tokens, state_dict=old.state_dict(), split_hash="same")
    runner.load_initial_weights(new, cfg, saved, allow_classifier_resize=True)
    for name, value in new.state_dict().items():
        expected = head if name == "style_encoder.classifier.weight" else saved["state_dict"][name]
        assert torch.equal(value, expected)
    with pytest.raises(RuntimeError, match="size mismatch"):
        runner.load_initial_weights(new, cfg, saved)
    with pytest.raises(RuntimeError, match="size mismatch"):
        runner.load_initial_weights(
            new, cfg | {"eval_only": True}, saved, allow_classifier_resize=True
        )
    del saved["state_dict"]["velocity.weight"]
    with pytest.raises(RuntimeError, match="Missing key"):
        runner.load_initial_weights(new, cfg, saved, allow_classifier_resize=True)


def test_main_config_optimizer_step():
    def parse(name):
        return runner.parse_args(
            ["--config", str(ROOT / "configs" / f"{name}.yaml"), "--device", "cpu"]
        )

    gate, main = parse("v3_stage3_1_gate"), parse("v3_main_45m")
    assert gate["max_steps"] == 3000 and gate["pretrain_synthetic_steps"] == 0
    assert gate["sampling"] == main["sampling"] and main["sampling"]["solver"] == "euler"
    assert main["train_k_max"] == 15 and main["max_steps"] == 40000
    model = StrokeFlowIC(stats=stats(), **main["model_args"])
    assert 40_000_000 <= sum(p.numel() for p in model.parameters()) <= 55_000_000
    optimizer = torch.optim.SGD(model.parameters(), lr=main["lr"])
    refs = words()
    batch = model.prepare_batch([(refs[:1], refs[1]), (refs[2:3], refs[3])])
    before = model.velocity.weight.detach().clone()
    loss = model.loss(batch)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, model.velocity.weight)


def test_multi_corpus_runner(tmp_path, monkeypatch):
    splits = _fixture_files(tmp_path)
    _, lookup, _ = load_frozen_dataset(tmp_path / "fixture")
    primary = tmp_path / "primary"
    normalization = build_cache(lookup.values(), splits, primary, "r2_abs")
    extra = build_extra_cache(words(), tmp_path / "extra", reference_stats=normalization)
    cfg = dict(
        extends=str(ROOT / "configs/v3_stage3_1_gate.yaml"),
        init_checkpoint=None,
        data_dir="fixture",
        eval_dir="scorers",
        cache_dir=str(primary),
        model_args=SMALL,
        extra_cache_dirs=[str(extra)],
        batch_size=2,
        micro_batch_size=2,
        eval_k=1,
        max_steps=1,
        eval_split="val",
        cfg_sweep=[],
        character_dropout=False,
        corpus_weights=[0, 1],
        max_targets_per_writer=1,
        oracle_duration_diag=False,
    )
    monkeypatch.chdir(tmp_path)
    Path("run.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(
        sys,
        "argv",
        ["run", "--device", "cpu", "--config", "run.yaml", "--eval-nfe", "1", "--no-ledger"],
    )
    runner.main()
    saved = torch.load(
        "checkpoints/v3_stage3_1_gate/model.pt", map_location="cpu", weights_only=True
    )
    assert saved["config"]["train_writer_ids"] == splits["train"] + ["iam_1"]
    assert saved["config"]["model_args"]["num_train_writers"] == 3
    assert saved["state_dict"]["style_encoder.classifier.weight"].size(0) == 3


@pytest.mark.usefixtures("offline_modal")
def test_modal_paths_and_dynamic_head(monkeypatch):
    worker = modal_runner.run_experiment_remote.get_raw_f()
    monkeypatch.chdir(modal_runner.ROOT)

    def fake_train(cmd, **kwargs):
        cfg = runner.parse_args(cmd[3:])
        assert cfg["extra_cache_dirs"] == [
            str(modal_runner.MOUNT / "data/processed/cache/iam_r2_abs")
        ]
        cfg.update(split_hash=modal_runner.split_hash(), train_writer_ids=["b", "iam_1"])
        cfg["model_args"]["num_train_writers"] = 2
        output = Path(cfg["output_root"]) / "outputs" / cfg["exp_id"]
        output.mkdir(parents=True)
        (output / "config.yaml").write_text(yaml.safe_dump(cfg))
        (output / "metrics.json").write_text(json.dumps(dict.fromkeys(modal_runner.COLUMNS, 0.5)))
        Image.new("RGB", (2, 2)).save(output / "audit_grid.png")

    def starmap(jobs, **kwargs):
        return [worker(*job) for job in jobs]

    monkeypatch.setattr(modal_runner, "subprocess", SimpleNamespace(run=fake_train))
    monkeypatch.setattr(modal_runner, "run_experiment_remote", SimpleNamespace(starmap=starmap))
    modal_runner.main(configs="configs/v3_main_45m.yaml", skip_sync=True, append_ledger=False)
    assert Path("outputs/v3_main_45m/config.yaml").exists()
