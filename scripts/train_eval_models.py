"""Train the two online evaluators on frozen BRUSH writers and score real queries."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from handwriting.data.brush import load_frozen_dataset
from handwriting.eval.online_htr import CharVocab, OnlineCTCHTR, ctc_loss
from handwriting.eval.suite import (
    legibility_metrics,
    moment_vector,
    style_metrics,
    r1_batch,
    predict_batchwise,
)
from handwriting.eval.writer_id import OnlineWriterEncoder
from handwriting.runtime import DEVICES, autocast, configure_device, default_device


def train_epoch(samples, writer_ids, htr, writer, optimizer, args, rng, epoch=1, target_margin=0.2):
    htr.train()
    writer.train()
    # Length-bucketed batches avoid padding every batch to outlier 1500-step sequences.
    ordered = sorted(samples, key=lambda s: len(s.points) + rng.uniform(-80.0, 80.0))
    batches = [
        ordered[start : start + args.batch_size]
        for start in range(0, len(ordered), args.batch_size)
    ]
    rng.shuffle(batches)
    losses = []
    parameters = [*htr.parameters(), *writer.parameters()]
    for step_idx, batch in enumerate(batches):
        # Warm up angular margin from 0 -> target_margin across epoch 1 to prevent hypersphere collapse.
        if epoch == 1:
            frac = max(0.0, (step_idx / max(1, len(batches)) - 0.35) / 0.65)
            writer.margin = target_margin * min(1.0, frac)
        else:
            writer.margin = target_margin
        x, lengths = r1_batch(batch, args.device)
        labels = torch.tensor([writer_ids[s.writer_id] for s in batch], device=args.device)
        moments = torch.tensor(
            np.stack([moment_vector(s)[:3] for s in batch]), dtype=torch.float32, device=args.device
        )
        ids = [htr.vocab.encode(s.text) for s in batch]
        targets = torch.tensor([c for text in ids for c in text], dtype=torch.long)
        target_lengths = torch.tensor(list(map(len, ids)))
        optimizer.zero_grad(set_to_none=True)
        with autocast(args.device, args.amp_bf16):
            log_probs, sizes = htr(x, lengths)
            recognition = ctc_loss(log_probs, targets, sizes, target_lengths)
            _, logits, estimates = writer(x, lengths, labels)
            identification = F.cross_entropy(logits, labels)
            moment_scale = moments.new_tensor([15.0, 1.0, 1.0])
            auxiliary = F.smooth_l1_loss(estimates / moment_scale, moments / moment_scale)
            loss = recognition + identification + 0.1 * auxiliary
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite loss on {[(s.writer_id, s.sample_id) for s in batch]}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5, error_if_nonfinite=True)
        optimizer.step()
        losses.append([float(v.detach()) for v in (recognition, identification, auxiliary)])
        if len(losses) % 100 == 0:
            avg = np.mean(losses[-100:], axis=0)
            print(
                f"  step {len(losses)}/{len(batches)} ctc={avg[0]:.3f} wid={avg[1]:.3f} mom={avg[2]:.3f}",
                flush=True,
            )
        if len(losses) == args.max_train_steps:
            break
    return dict(zip(("ctc", "writer", "moment"), np.mean(losses, axis=0).tolist()))


@torch.inference_mode()
def score(htr, writer, lookup, manifest, allowed, args):
    htr.eval()
    writer.eval()
    references, targets, seen = [], [], []
    for row in manifest:
        if row["k"] != args.k:
            continue
        wid = row["writer_id"]
        if wid not in allowed:
            raise ValueError("manifest references a writer outside its split")
        ids = row["reference_ids"]
        if len(set(ids)) != args.k or any(t["sample_id"] in ids for t in row["targets"]):
            raise ValueError("invalid K-shot partition")
        prompt = [lookup[wid, sid] for sid in ids]
        references.extend(prompt)
        chars = set("".join(s.text for s in prompt))
        for target in row["targets"][: args.max_targets_per_writer]:
            targets.append(lookup[wid, target["sample_id"]])
            seen.append(chars)
    if not targets:
        raise ValueError(f"no frozen targets for K={args.k}")

    with autocast(args.device, args.amp_bf16):
        gallery, _ = predict_batchwise(references, writer, None, args.batch_size)
        queries, predictions = predict_batchwise(targets, writer, htr, args.batch_size)
    metrics = legibility_metrics(predictions, [s.text for s in targets], seen)
    metrics.update(
        style_metrics(
            queries, [s.writer_id for s in targets], gallery, [s.writer_id for s in references]
        )
    )
    metrics["queries"] = len(targets)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/brush"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/eval"))
    parser.add_argument(
        "--device",
        choices=DEVICES,
        default=default_device(),
    )
    parser.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--max-train-steps", type=int, help="limit batches per epoch for smoke runs"
    )
    parser.add_argument(
        "--max-targets-per-writer", type=int, help="limit val/test queries for smoke runs"
    )
    parser.add_argument("--init-htr", type=Path, help="optional HTR checkpoint to warm-start")
    args = parser.parse_args()
    if any(
        v is not None and v <= 0
        for v in (
            args.epochs,
            args.batch_size,
            args.lr,
            args.k,
            args.max_train_steps,
            args.max_targets_per_writer,
        )
    ):
        parser.error("training settings and limits must be positive")
    rng = random.Random(args.seed)
    configure_device(args.device)
    torch.manual_seed(args.seed)
    splits, lookup, manifests = load_frozen_dataset(args.data_dir)
    writer_ids = {w: i for i, w in enumerate(splits["train"])}
    train = [s for s in lookup.values() if s.writer_id in writer_ids]
    vocab = CharVocab(train)
    htr = OnlineCTCHTR(vocab).to(args.device)
    if args.init_htr is not None:
        ckpt = torch.load(args.init_htr, map_location="cpu", weights_only=True)
        htr.load_state_dict(ckpt["state_dict"])
    writer = OnlineWriterEncoder(len(writer_ids)).to(args.device)
    optimizer = torch.optim.AdamW([*htr.parameters(), *writer.parameters()], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run = dict(config=config, split_hash=splits["split_hash"])
    history = []
    for epoch in range(1, args.epochs + 1):
        losses = train_epoch(train, writer_ids, htr, writer, optimizer, args, rng, epoch=epoch)
        scheduler.step()
        val = score(htr, writer, lookup, manifests["val"], splits["val"], args)
        history.append(dict(epoch=epoch, losses=losses, val=val))
        print(json.dumps(history[-1], allow_nan=False), flush=True)
        for name, model, metadata in (
            ("htr", htr, dict(tokens=vocab.tokens)),
            ("writer", writer, dict(writer_ids=writer_ids)),
        ):
            torch.save(
                dict(**run, epoch=epoch, state_dict=model.state_dict(), **metadata),
                args.output_dir / f"{name}.pt",
            )
    test = score(htr, writer, lookup, manifests["test"], splits["test"], args)
    print(json.dumps(dict(test=test), allow_nan=False))
    metrics = dict(**run, history=history, val=val, test=test)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
