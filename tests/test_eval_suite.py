import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from handwriting.data.brush import save_processed_dataset
from handwriting.data.splits import build_frozen_splits
from handwriting.data.synthetic import SyntheticWriterGenerator
from handwriting.eval.online_htr import (
    CharVocab,
    OnlineCTCHTR,
    compute_cer,
    compute_seen_unseen_cer,
    ctc_loss,
    decode_greedy,
    forced_align,
)
from handwriting.eval.renderer import export_svg, render_appearance, render_neutral, save_audit_grid
from handwriting.eval.suite import EvalCase, append_ledger_row, evaluate, legibility_metrics
from handwriting.eval.writer_id import (
    OnlineWriterEncoder,
    writer_cosine_sim,
    writer_top1_top5,
    writer_verification_eer,
)
from handwriting.ingest import AppearanceProfile


def test_neutral_no_bridges_width_invariant_antialias():
    points = np.array([[0, 1, 1, 0], [0, 0, 1, 1], [2, 1, 2, 0], [2, 0, 3, 1]], float)
    im = render_neutral(points)
    assert im.ndim == 2 and im.shape[0] == 64 and im.dtype == np.uint8
    assert (im[:, im.shape[1] // 2] == 255).all()
    assert im.min() < 32 and len(np.unique(im)) > 3
    np.testing.assert_array_equal(im, render_neutral(points[:, [0, 1, 3]]))
    points[:, 2] = 123
    np.testing.assert_array_equal(im, render_neutral(points))
    assert render_neutral(np.empty((0, 3))).min() == 255
    assert render_neutral([[0, 0, 1]]).min() < 128


def test_appearance_svg_and_grid(tmp_path):
    sample = SyntheticWriterGenerator().generate("a!")
    app = AppearanceProfile(0.08, 0.8, (12, 30, 125), (250, 246, 211))
    im = render_appearance(sample, app)
    assert im.shape[0] == 96 and im.shape[2] == 3
    np.testing.assert_array_equal(im[0, 0], app.bg_rgb)
    assert (im == app.ink_rgb).all(axis=2).any()
    flat = render_appearance(sample, AppearanceProfile(0.08, 0, app.ink_rgb, app.bg_rgb))
    assert not np.array_equal(im, flat)
    for profile in (app, None):
        path = tmp_path / "writing.svg"
        export_svg(sample, path, profile)
        root = ET.parse(path).getroot()
        assert root.tag.endswith("svg") and "viewBox" in root.attrib
        assert root.findall("{*}circle")
        assert root.findall("{*}line" if profile else "{*}polyline")
    row = dict(
        reference=sample,
        generated=sample.geometry,
        held_out=sample,
        appearance=app,
        writer_id="test",
        k=5,
        cer=0.12,
        writer_cos_sim=0.94,
    )
    path = tmp_path / "grid.png"
    save_audit_grid([row, row], path)
    with Image.open(path) as grid:
        assert grid.format == "PNG" and grid.info["dpi"][0] == pytest.approx(300, abs=0.1)
        assert grid.width > 2000 and grid.height > 500
        for column in np.split(np.asarray(grid)[130:285], 4, axis=1):
            assert column.min() < 100


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_htr_and_writer_training_padding_and_gradients(device):
    torch.manual_seed(23)
    vocab = CharVocab(["aب", "a字"])
    htr = OnlineCTCHTR(vocab).to(device)
    writer = OnlineWriterEncoder(6).to(device)
    for model in (htr, writer):
        assert 1_200_000 <= sum(p.numel() for p in model.parameters()) <= 2_000_000
    x = torch.randn(3, 17, 3, device=device)
    lengths = torch.tensor([9, 17, 1])
    probs, sizes = htr(x, lengths)
    assert probs.shape == (3, 9, len(vocab)) and sizes.tolist() == [5, 9, 1]
    torch.testing.assert_close(probs.exp().sum(-1), torch.ones_like(probs[:, :, 0]))
    targets = torch.tensor(vocab.encode("aa字بa"))
    recognition = ctc_loss(probs, targets, sizes, torch.tensor([2, 2, 1]))
    assert recognition.device.type == device and recognition.dtype == torch.float32
    labels = torch.tensor([0, 1, 5], device=device)
    emb, logits, moments = writer(x, lengths, labels)
    assert emb.shape == (3, 128) and logits.shape == (3, 6) and moments.shape == (3, 3)
    torch.testing.assert_close(emb.norm(dim=1), torch.ones(3, device=device))
    with torch.no_grad():
        htr.eval()
        writer.eval()
        probs_e, _ = htr(x, lengths)
        emb_e, logits_e, _ = writer(x, lengths, labels)
        single = x[:1, :9]
        torch.testing.assert_close(htr(single)[0][0], probs_e[0, :5], atol=1e-5, rtol=1e-4)
        single_emb, plain, _ = writer(single)
        torch.testing.assert_close(single_emb[0], emb_e[0], atol=1e-5, rtol=1e-4)
        assert float(plain[0, 0] - logits_e[0, 0]) == pytest.approx(
            writer.margin * writer.scale, abs=1e-4
        )
        htr.train()
        writer.train()
    loss = recognition + F.cross_entropy(logits, labels).cpu() + moments.square().mean().cpu()
    assert torch.isfinite(loss)
    loss.backward()
    for model in (htr, writer):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_vocab_and_greedy():
    vocab = CharVocab(["éب字", "🙂🙂"])
    assert vocab.tokens[:2] == ["<blank>", "<unk>"]
    assert vocab.encode("?") == [1] and vocab.decode([0, 1]) == "�"
    a, b = vocab.encode("🙂ب")
    logits = F.one_hot(torch.tensor([[a, a, 0, a, b, b], [0, b, b, 0, 1, a]]), len(vocab)).float()
    assert decode_greedy(logits, vocab) == ["🙂🙂ب", "ب�🙂"]
    assert OnlineCTCHTR(vocab).decode_greedy(logits, [4, 3]) == ["🙂🙂", "ب"]


@pytest.mark.parametrize(
    "pred,ref,seen,expected",
    [
        ("", "", set(), (0, 0)),
        ("", "abc", {"a"}, (1, 1)),
        ("axc", "abc", {"a", "c"}, (0, 1)),
        ("a字!b", "a字b", {"a", "b"}, (0, 1)),
        ("xabc", "abc", {"a", "c"}, (0.5, 0)),
        ("bc", "abc", {"a"}, (1, 0)),
        ("aaaa", "a", {"a"}, (3, 0)),
    ],
)
def test_unicode_edit_backtrace(pred, ref, seen, expected):
    assert compute_seen_unseen_cer(pred, ref, seen) == expected
    support = sum(c in seen for c in ref)
    assert compute_cer(pred, ref) == pytest.approx(
        (support * expected[0] + (len(ref) - support) * expected[1]) / max(1, len(ref))
    )


def test_cer_weighting_and_zero_denominators():
    assert compute_cer("kitten", "sitting") == pytest.approx(3 / 7)
    assert compute_cer("ab", "") == 2
    m = legibility_metrics(["a", "xyz"], ["b", "xyz"], [set(), set("xyz")])
    assert m["cer_overall"] == 0.25 and m["cer_unseen"] == 1 and m["cer_seen"] == 0
    assert np.isfinite(list(m.values())).all()


def test_viterbi_repeats_skips_impossible_and_non_greedy_path():
    ids = [0, 2, 2, 0, 2, 3, 3, 0]
    p = F.one_hot(torch.tensor(ids), 4).float().log()
    assert forced_align(p, [2, 2, 3]) == [(1, 3), (4, 5), (5, 7)]
    assert forced_align(p, []) == []
    assert forced_align(torch.tensor([[0.0, -1.0, -3.0], [0.0, -3.0, -1.0]]), [1, 2]) == [
        (0, 1),
        (1, 2),
    ]
    with pytest.raises(ValueError, match="too few"):
        forced_align(p[:2], [2, 2])
    with pytest.raises(ValueError, match="nonblank"):
        forced_align(p, [0])
    with pytest.raises(ValueError, match="finite"):
        forced_align(p, [1])


def test_gallery_multi_shot_rank_cosine_and_tied_eer():
    gallery = torch.eye(7).repeat_interleave(2, dim=0)
    names = list("abcdefg")
    ids = [n for n in names for _ in range(2)]
    queries = torch.eye(7)
    assert writer_cosine_sim(queries, queries) == pytest.approx(1)
    assert writer_cosine_sim(queries[0], queries[2]) == 0
    assert writer_top1_top5(queries, names, gallery, ids) == (1, 1)
    assert writer_verification_eer(queries, names, gallery, ids) == 0
    assert writer_verification_eer(torch.ones_like(queries), names, gallery, ids) == pytest.approx(
        0.5
    )
    assert writer_top1_top5(torch.arange(7).float()[None], ["b"], gallery, ids) == (0, 0)
    assert writer_top1_top5(torch.arange(7).float()[None], ["c"], gallery, ids) == (0, 1)
    with pytest.raises(ValueError, match="impostor"):
        writer_verification_eer(queries[:1], ["a"], gallery[:1], ["a"])


def test_suite_and_reference_separation():
    generators = [SyntheticWriterGenerator(seed=i) for i in (1, 2)]
    refs = [w.generate("a") for w in generators]
    targets = [w.generate("ab") for w in generators for _ in range(2)]
    htr = OnlineCTCHTR(CharVocab(["ab"]))
    writer = OnlineWriterEncoder(3)
    cases = [EvalCase(s.geometry, s) for s in targets]
    metrics = evaluate(cases, refs, htr, writer, batch_size=2)
    assert htr.training and writer.training
    assert set(metrics) == {
        "cer_overall",
        "cer_seen",
        "cer_unseen",
        "unseen_to_seen_cer_ratio",
        "writer_cos_sim",
        "writer_top1",
        "writer_top5",
        "writer_eer",
        "moment_err_slant",
        "moment_err_aspect",
        "moment_err_lift_ratio",
        "moment_err_baseline",
        "intra_writer_diversity_ratio",
    }
    assert np.isfinite(list(metrics.values())).all()
    assert metrics["intra_writer_diversity_ratio"] == pytest.approx(1)
    assert all(v == 0 for k, v in metrics.items() if k.startswith("moment_err"))
    with pytest.raises(ValueError, match="disjoint"):
        evaluate(cases, targets, htr, writer)


def test_ledger_is_append_only_and_finite(tmp_path):
    path = tmp_path / "ledger.jsonl"

    def append(name, value):
        return append_ledger_row(
            name, "a" * 40, "configs/eval.yaml", "b" * 64, {"cer": value}, "audit.png", path
        )

    rows = [append("first", 0.1), append("二", np.float32(0.2))]
    with pytest.raises(ValueError, match="duplicate"):
        append("first", 0.3)
    with pytest.raises(ValueError):
        append("invalid", np.nan)
    assert [json.loads(line) for line in path.read_text().splitlines()] == rows
    assert all(len(row) == 7 and row["timestamp"].endswith("+00:00") for row in rows)


def test_train_cli_frozen_split_checkpoints(tmp_path):
    samples = []
    for i in range(6):
        generator = SyntheticWriterGenerator(seed=i)
        samples.extend(generator.generate("ab") for _ in range(2))
    splits = build_frozen_splits(samples, train_frac=1 / 3, val_frac=1 / 3, ks=[1])
    for s in samples:
        if s.writer_id not in splits["train"]:
            s.text = "漢字"
    save_processed_dataset(samples, tmp_path)
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    output = tmp_path / "eval"
    script = Path(__file__).resolve().parents[1] / "scripts/train_eval_models.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--data-dir",
            str(tmp_path),
            "--output-dir",
            str(output),
            "--device",
            "cpu",
            "--k",
            "1",
            "--batch-size",
            "2",
            "--max-train-steps",
            "1",
        ],
        check=True,
    )
    run = json.loads((output / "metrics.json").read_text())
    assert run["split_hash"] == splits["split_hash"]
    for split in ("val", "test"):
        assert run[split]["queries"] == 2 and np.isfinite(list(run[split].values())).all()
    htr = torch.load(output / "htr.pt", map_location="cpu", weights_only=True)
    writer = torch.load(output / "writer.pt", map_location="cpu", weights_only=True)
    assert htr["tokens"] == ["<blank>", "<unk>", "a", "b"]
    assert list(writer["writer_ids"]) == splits["train"]
    OnlineCTCHTR(CharVocab(["ab"])).load_state_dict(htr["state_dict"])
    OnlineWriterEncoder(2).load_state_dict(writer["state_dict"])


def test_empty_sequence_is_rejected_before_pooling():
    for encoder in (OnlineWriterEncoder(2), OnlineCTCHTR(CharVocab("a"))):
        with pytest.raises(ValueError, match="length"):
            encoder(torch.zeros(2, 2, 3), [0, 2])
