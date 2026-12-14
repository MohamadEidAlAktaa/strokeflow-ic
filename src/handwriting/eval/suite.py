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
from .writer_id import writer_cosine_sim, writer_top1_top5, writer_verification_eer


def legibility_metrics(predictions, texts, seen_sets):
    counts = np.zeros((2, 2), dtype=np.int64)
    for pred, text, seen in zip(predictions, texts, seen_sets, strict=True):
        counts += _edit_counts(pred, text, seen)
    seen, unseen = counts[:, 0] / np.maximum(1, counts[:, 1])
    return dict(
        cer_overall=float(counts[:, 0].sum() / max(1, counts[:, 1].sum())),
        cer_seen=float(seen),
        cer_unseen=float(unseen),
        unseen_to_seen_cer_ratio=float(unseen / max(1e-8, seen)),
    )


def style_metrics(queries, writers, refs, ref_writers):
    top1, top5 = writer_top1_top5(queries, writers, refs, ref_writers)
    metrics = dict(writer_top1=top1, writer_top5=top5)
    if len(set(ref_writers)) > 1:
        metrics["writer_eer"] = writer_verification_eer(queries, writers, refs, ref_writers)
    gallery = defaultdict(list)
    for writer, ref in zip(ref_writers, refs, strict=True):
        gallery[writer].append(ref)
    means = {writer: torch.stack(values).mean(0) for writer, values in gallery.items()}
    metrics["writer_cos_sim"] = writer_cosine_sim(queries, torch.stack([means[w] for w in writers]))
    return metrics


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
    device = next(writer.parameters()).device
    embeddings, predictions = [], []
    for i in range(0, len(samples), batch_size):
        x, lengths = r1_batch(samples[i : i + batch_size], device)
        embeddings.append(writer(x, lengths)[0].cpu())
        if htr is not None:
            logits, sizes = htr(x.to(next(htr.parameters()).device), lengths)
            predictions.extend(htr.decode_greedy(logits, sizes))
    return torch.cat(embeddings), predictions


def _diversity(groups, generated, real):
    # Pool within-(writer, transcript) variances, never across different words.
    variances = np.zeros((2, generated.shape[1]))
    for indices in groups.values():
        if len(indices) > 1:
            for row, values in zip(variances, (generated, real)):
                row += values[indices].var(axis=0) * len(indices)
    valid = variances[1] > 1e-12
    return float((variances[0, valid] / variances[1, valid]).mean()) if valid.any() else 0.0


def evaluate(cases, references, htr, writer, batch_size=32, *, audit_indices=()):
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
    finally:
        writer.train(modes[0])
        htr.train(modes[1])
    metrics = legibility_metrics(predictions, [s.text for s in real], [seen[w] for w in writers])
    metrics.update(style_metrics(queries, writers, refs, ref_writers))
    gen_m, real_m = [np.stack([moment_vector(s) for s in data]) for data in (generated, real)]
    # Keep the legacy geometry-array comparison schema. Generator runs supply
    # canonical samples, with native token decisions recorded before decoding.
    if all(isinstance(s, CanonicalStrokeSample) for s in generated):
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
            gallery = refs[[w == writers[i] for w in ref_writers]]
            details.append(
                dict(
                    cer=compute_cer(predictions[i], real[i].text),
                    writer_cos_sim=writer_cosine_sim(queries[i], gallery.mean(0)),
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
