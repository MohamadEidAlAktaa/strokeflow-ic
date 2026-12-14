"""Overfit a fixed set of train phrases, then sample from transcripts and disjoint prompts."""

import argparse
import json
import random
from pathlib import Path

import torch

from handwriting.data.brush import load_frozen_dataset
from handwriting.eval.online_htr import CharVocab
from handwriting.model import StrokeFlowIC
from handwriting.runtime import DEVICES, configure_device, default_device
from run_experiment import ROOT, load_cache, load_evaluators, read_config, score, train, write_json


class FixedPairs:
    """Reserve one reference per writer and shuffle the same targets every epoch."""

    def __init__(self, dataset, splits, count, cap, seed):
        self.rng = random.Random(seed)
        writers = set(splits["train"])
        groups = {}
        for s in dataset:
            if s.writer_id in writers and s.text and len(s.pen):
                groups.setdefault(s.writer_id, []).append(s)
        candidates = []
        for group in groups.values():
            self.rng.shuffle(group)
            ref = group[0]
            candidates.extend(([ref], s) for s in group[1:] if len(s.pen) <= cap)
        if len(candidates) < count:
            raise ValueError(
                f"only {len(candidates)} eligible training targets for {count} requested"
            )
        self.pairs = self.rng.sample(candidates, count)
        self.pending = []

    def draw(self, synthetic, progress):
        if not self.pending:
            self.pending = self.pairs.copy()
            self.rng.shuffle(self.pending)
        return self.pending.pop()

    def evaluation_groups(self, lookup):
        groups = {}
        for (ref,), target in self.pairs:
            wid = target.writer_id
            _, targets = groups.setdefault(wid, ([lookup[wid, ref.sample_id]], []))
            targets.append(lookup[wid, target.sample_id])
        return list(groups.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--representation", "--repr", choices=["r1_abs", "r2_abs"], default="r2_abs"
    )
    parser.add_argument("--config", type=Path, help="override the default experiment architecture")
    parser.add_argument("--data-dir", default="data/processed/brush")
    parser.add_argument("--eval-dir", default="checkpoints/eval")
    parser.add_argument("--cache-dir", default="data/processed/cache")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--device",
        choices=DEVICES,
        default=default_device(),
    )
    parser.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--nfe", type=int, default=32)
    parser.add_argument("--solver", choices=("midpoint", "euler"), default="midpoint")
    parser.add_argument("--timestep-sampling", choices=("logit_normal", "uniform"), default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.steps, args.samples, args.batch_size, args.lr, args.nfe) <= 0:
        parser.error("positive budgets required")
    cfg = read_config(args.config or ROOT / f"configs/exp_002_{args.representation}.yaml")
    if args.amp_bf16 is not None:
        cfg["amp_bf16"] = args.amp_bf16
    options = cfg["model_args"].copy()
    name = options["representation"]
    output = args.output_dir or Path("outputs") / f"gate0_{name}"
    cfg.update(
        data_dir=args.data_dir,
        eval_dir=args.eval_dir,
        cache_dir=args.cache_dir,
        device=args.device,
        seed=args.seed,
        lr=args.lr,
        warmup_steps=0,
        log_every=50,
        max_steps=args.steps,
        batch_size=args.batch_size,
        micro_batch_size=args.batch_size,
        pretrain_synthetic_steps=0,
        sampling=dict(nfe=args.nfe, solver=args.solver, cfg_text=1.0, cfg_style=1.0),
    )
    configure_device(args.device)
    torch.manual_seed(args.seed)
    splits, lookup, _ = load_frozen_dataset(args.data_dir)
    evaluators = load_evaluators(cfg, splits)
    dataset = load_cache(cfg, splits)
    vocab = CharVocab(s for s in dataset if s.writer_id in splits["train"])
    options.update(
        text_drop_prob=0,
        style_drop_prob=0,
        ref_text_drop_prob=0,
        boundary_jitter=0,
        random_ref_window=False,
    )
    if args.timestep_sampling is not None:
        options["timestep_sampling"] = args.timestep_sampling
    model = StrokeFlowIC(vocab, stats=dataset.stats, **options).to(args.device)
    pairs = FixedPairs(dataset, splits, args.samples, model.max_target_len, args.seed)
    groups = pairs.evaluation_groups(lookup)
    output.mkdir(parents=True, exist_ok=True)
    history = []
    steps, elapsed = train(
        model, pairs, cfg, on_log=lambda step, row: history.append(dict(step=step, **row))
    )
    metrics = score(model, groups, evaluators, cfg, False, elapsed, output / "audit_grid.png")
    ratio = history[-1]["flow_blind_ratio"]
    passed = ratio < 0.15 and metrics["cer_overall"] < 0.15
    metrics.update(
        steps=steps,
        flow_blind_ratio=ratio,
        passed=passed,
        history=history,
        representation=name,
        model_args=options,
        seed=args.seed,
        split_hash=splits["split_hash"],
        sampling=cfg["sampling"],
        samples=[
            dict(writer_id=t.writer_id, sample_id=t.sample_id, reference_id=r.sample_id)
            for (r,), t in pairs.pairs
        ],
    )
    write_json(output / "metrics.json", metrics)
    print(
        json.dumps({k: metrics[k] for k in ("flow_blind_ratio", "cer_overall", "writer_cos_sim")})
    )
    print(
        "Gate 0",
        "PASS" if passed else "FAIL",
        "(requires flow_blind_ratio < 0.15 and cer_overall < 0.15)",
    )


if __name__ == "__main__":
    main()
