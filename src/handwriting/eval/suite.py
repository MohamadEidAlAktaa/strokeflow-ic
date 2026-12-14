"""Sample-weighted style and character-weighted legibility on one K-shot run."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from ..repr.metrics import MOMENTS as MOMENTS, moment_vector
from ..repr.r1_arclength import encode_r1
from ..schema import CanonicalStrokeSample
from .online_htr import _edit_counts, compute_cer
from .writer_id import ranked_hits, writer_verification_eer


def legibility_metrics(predictions, texts, seen_sets):
    counts = np.zeros((2, 2), dtype=np.int64)
    for pred, text, seen in zip(predictions, texts, seen_sets, strict=True):
        counts += _edit_counts(pred, text, seen)
    return _cer_metrics(counts)


def _cer_metrics(counts):
    seen, unseen = counts[:, 0] / np.maximum(1, counts[:, 1])
    return dict(
        cer_overall=float(counts[:, 0].sum() / max(1, counts[:, 1].sum())),
        cer_seen=float(seen),
        cer_unseen=float(unseen),
        unseen_to_seen_cer_ratio=float(unseen / max(1e-8, seen)),
    )


def style_metrics(queries, writers, refs, ref_writers):
    return _style_scores(queries, writers, refs, ref_writers)[0]


def _style_scores(queries, writers, refs, ref_writers):
    hits = ranked_hits(queries, writers, refs, ref_writers)
    metrics = dict(
        writer_top1=float(hits[:, 0].mean()), writer_top5=float(hits[:, :5].any(1).mean())
    )
    if len(set(ref_writers)) > 1:
        metrics["writer_eer"] = writer_verification_eer(queries, writers, refs, ref_writers)
    gallery = defaultdict(list)
    for writer, ref in zip(ref_writers, refs, strict=True):
        gallery[writer].append(ref)
    means = {writer: torch.stack(values).mean(0) for writer, values in gallery.items()}
    cosine = (
        torch.nn.functional.cosine_similarity(
            queries.float(), torch.stack([means[w] for w in writers]).float()
        )
        .detach()
        .cpu()
    )
    metrics["writer_cos_sim"] = float(cosine.mean())
    return metrics, hits[:, 0], cosine.numpy()


def writer_bootstrap_cis(writers, edit_counts, top1, cosine, slant_errors, *, n_boot=1000, seed=42):
    """Resample whole writers, preserving the fixed gallery and metric denominators.

    Each query supplies a (seen/unseen, errors/support) table and three scores.
    Pool counts before division so CER remains character-weighted.
    """
    if not len(writers) or n_boot < 1:
        raise ValueError("expected writers and a positive bootstrap count")
    ids, index = np.unique(writers, return_inverse=True)
    counts = np.asarray(edit_counts)
    values = np.column_stack(
        (counts.sum(1), counts[:, 1], top1, cosine, slant_errors, np.ones(len(writers)))
    )
    totals = np.zeros((len(ids), values.shape[1]))
    np.add.at(totals, index, values)
    draws = np.random.default_rng(seed).integers(len(ids), size=(n_boot, len(ids)))
    samples = totals[draws].sum(1)
    errors, chars, unseen_errors, unseen_chars, hits, cos, slant, queries = samples.T
    ratios = np.column_stack(
        (
            errors / np.maximum(1, chars),
            unseen_errors / np.maximum(1, unseen_chars),
            hits / queries,
            cos / queries,
            slant / queries,
        )
    )
    bounds = np.percentile(ratios, [2.5, 97.5], axis=0)
    keys = ("cer_overall", "cer_unseen", "writer_top1", "writer_cos_sim", "moment_err_slant")
    return {
        f"{key}_ci_{side}": float(value)
        for side, row in zip(("lo", "hi"), bounds)
        for key, value in zip(keys, row)
    }


@dataclass
class EvalCase:
    generated: CanonicalStrokeSample | np.ndarray
    held_out: CanonicalStrokeSample


def r1_batch(samples, device):
    sequences = [torch.from_numpy(encode_r1(s)[0]) for s in samples]
    lengths = torch.tensor(list(map(len, sequences)))
    if lengths.min() == 0:
        raise ValueError("expected nonempty trajectories")
    return pad_sequence(sequences, batch_first=True).to(device), lengths


@torch.inference_mode()
def predict_batchwise(samples, writer, htr, batch_size):
    device = next((writer if writer is not None else htr).parameters()).device
    embeddings, predictions = [], []
    for i in range(0, len(samples), batch_size):
        x, lengths = r1_batch(samples[i : i + batch_size], device)
        if writer is not None:
            embeddings.append(writer(x, lengths)[0].cpu())
        if htr is not None:
            logits, sizes = htr(x.to(next(htr.parameters()).device), lengths)
            predictions.extend(htr.decode_greedy(logits, sizes))
    return torch.cat(embeddings) if embeddings else None, predictions


def _diversity(groups, generated, real):
    # Pool within-(writer, transcript) variances, never across different words.
    variances = np.zeros((2, generated.shape[1]))
    for indices in groups.values():
        if len(indices) > 1:
            for row, values in zip(variances, (generated, real)):
                row += values[indices].var(axis=0) * len(indices)
    valid = variances[1] > 1e-12
    return float((variances[0, valid] / variances[1, valid]).mean()) if valid.any() else 0.0


def evaluate(
    cases, references, htr, writer, batch_size=32, *, audit_indices=(), oracle_samples=None
):
    """Evaluate one fixed reference set per writer, using only online models.

    With nonempty audit_indices also return per-case CER and style cosine
    in the requested order, reusing the same evaluator predictions.
    Diversity is zero when no repeated word has measurable real variance.
    A seen CER floor of 1e-8 keeps the ratio finite on perfect seen text.
    """
    cases, references = list(cases), list(references)
    if not cases or not references:
        raise ValueError("expected generated cases and references")
    real = [c.held_out for c in cases]
    generated = [c.generated for c in cases]
    writers = [s.writer_id for s in real]
    ref_writers = [s.writer_id for s in references]
    seen = defaultdict(set)
    ref_ids = set()
    for s in references:
        seen[s.writer_id].update(s.text)
        ref_ids.add((s.writer_id, s.sample_id))
    if any((s.writer_id, s.sample_id) in ref_ids or s.writer_id not in seen for s in real):
        raise ValueError("each writer needs references disjoint from held-out targets")
    modes = writer.training, htr.training
    writer.eval()
    htr.eval()
    try:
        refs, _ = predict_batchwise(references, writer, None, batch_size)
        queries, predictions = predict_batchwise(generated, writer, htr, batch_size)
        if oracle_samples is not None:
            _, oracle_preds = predict_batchwise(oracle_samples, None, htr, batch_size)
    finally:
        writer.train(modes[0])
        htr.train(modes[1])
    counts = np.stack(
        [
            _edit_counts(pred, s.text, seen[s.writer_id])
            for pred, s in zip(predictions, real, strict=True)
        ]
    )
    metrics = _cer_metrics(counts.sum(0))
    style, hits, cosine = _style_scores(queries, writers, refs, ref_writers)
    metrics.update(style)
    gen_m, real_m = [np.stack([moment_vector(s) for s in data]) for data in (generated, real)]
    if oracle_samples is not None:
        metrics["oracle_dur_cer_overall"] = legibility_metrics(
            oracle_preds, [s.text for s in real], [seen[w] for w in writers]
        )["cer_overall"]
        slants = defaultdict(list)
        for ref in references:
            slants[ref.writer_id].append(moment_vector(ref)[0])
        metrics["real_gt_slant_err"] = float(
            np.mean([np.abs(row[0] - slants[w]).mean() for row, w in zip(real_m, writers)])
        )
    # Keep the legacy geometry-array comparison schema. Generator runs supply
    # canonical samples, with native token decisions recorded before decoding.
    if all(isinstance(s, CanonicalStrokeSample) for s in generated):
        metrics.update(
            writer_bootstrap_cis(writers, counts, hits, cosine, np.abs(gen_m[:, 0] - real_m[:, 0]))
        )
        metrics["lift_rate_gen"] = float(gen_m[:, MOMENTS.index("pen_lift_ratio")].mean())
        if all("lift_rate_raw" in s.meta for s in generated):
            raw = float(np.mean([s.meta["lift_rate_raw"] for s in generated]))
            metrics.update(
                lift_rate_raw=raw,
                decode_guardrails=int(any(s.meta.get("decode_guardrails") for s in generated)),
            )
            metrics["lift_rate@x1"] = raw
    errors = np.abs(gen_m - real_m).mean(0)
    for name, value in zip(("slant", "aspect", "lift_ratio", "baseline"), errors):
        metrics[f"moment_err_{name}"] = float(value)
    groups = defaultdict(list)
    for i, s in enumerate(real):
        groups[s.writer_id, s.text].append(i)
    metrics["intra_writer_diversity_ratio"] = _diversity(groups, gen_m, real_m)
    if audit_indices:
        details = []
        for i in audit_indices:
            details.append(
                dict(
                    cer=compute_cer(predictions[i], real[i].text),
                    writer_cos_sim=float(cosine[i]),
                )
            )
        return metrics, details
    return metrics


def append_ledger_row(
    exp_id,
    git_commit,
    config_path,
    split_hash,
    metrics,
    audit_grid_path,
    ledger_path="experiments/ledger.jsonl",
):
    """Append a complete run conforming to experiments/README.md."""
    if (
        not isinstance(exp_id, str)
        or not exp_id.strip()
        or not re.fullmatch("[0-9a-f]{40}", git_commit)
        or not re.fullmatch("[0-9a-f]{64}", split_hash)
    ):
        raise ValueError("expected run ID, full Git SHA and SHA-256 split hash")
    for path in (config_path, audit_grid_path):
        if Path(path).is_absolute() or ".." in Path(path).parts or not Path(path).parts:
            raise ValueError("artifacts must be repository-relative")
    if not metrics or not all(
        isinstance(key, str)
        and isinstance(v, (float, int, np.integer, np.floating))
        and not isinstance(v, bool)
        for key, v in metrics.items()
    ):
        raise ValueError("metrics must be numeric")
    row = dict(
        exp_id=exp_id,
        git_commit=git_commit,
        timestamp=datetime.now(timezone.utc).isoformat(),
        config_path=str(config_path),
        split_hash=split_hash,
        metrics={k: float(v) for k, v in metrics.items()},
        audit_grid_path=str(audit_grid_path),
    )
    line = json.dumps(row, ensure_ascii=False, allow_nan=False)
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as f:
        f.seek(0)
        if any(json.loads(previous)["exp_id"] == exp_id for previous in f):
            raise ValueError(f"duplicate experiment ID: {exp_id}")
        f.write(line + "\n")
    return row
