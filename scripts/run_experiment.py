"""Train one Fable arm, score the frozen K-shot prompts and record its artifacts."""

import argparse
import json
import math
import random
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import partial
from itertools import accumulate
from pathlib import Path
from time import perf_counter

import torch
import yaml

from handwriting.data.augment import (
    CharacterDropoutCurriculum,
    DerenderingNoiseAugmentor,
    PairConsistentAugmentor,
)
from handwriting.data.brush import load_frozen_dataset
from handwriting.data.cache import CachedStrokeDataset, affine_pair, fit_stroke
from handwriting.data.glyphs import GLYPHS
from handwriting.data.synthetic import SyntheticWriterGenerator
from handwriting.eval.online_htr import CharVocab, OnlineCTCHTR
from handwriting.eval.renderer import save_audit_grid
from handwriting.eval.suite import EvalCase, append_ledger_row, evaluate
from handwriting.eval.writer_id import OnlineWriterEncoder
from handwriting.experiment import read_config, valid_exp_id
from handwriting.ingest.appearance import AppearanceProfile
from handwriting.model import MDNBaseline, StrokeFlowIC, adapt_writer_lora, compute_char_durations
from handwriting.model.conditioning import align_reference, encode
from handwriting.runtime import DEVICES, autocast, configure_device, default_device, timestamp

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--split", choices=["val", "test"])
    parser.add_argument("--exp-id")
    parser.add_argument("--data-dir")
    parser.add_argument("--eval-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--output-root")
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--eval-only", action="store_true", default=None)
    parser.add_argument("--kill-step", type=int)
    parser.add_argument("--min-style-top1", type=float)
    parser.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction)
    parser.add_argument("--pen-threshold", type=float)
    parser.add_argument("--eval-nfe", dest="nfe", type=int)
    parser.add_argument("--cfg-text", "--eval-cfg-text", type=float)
    parser.add_argument("--cfg-style", "--eval-cfg-style", type=float)
    for arg in ("max-steps", "eval-k", "max-eval-writers", "max-targets-per-writer"):
        parser.add_argument("--" + arg, type=int)
    parser.add_argument("--no-ledger", action="store_true", default=None)
    args = vars(parser.parse_args(argv))
    config = read_config(args.pop("config"))
    for key in ("nfe", "cfg_text", "cfg_style", "pen_threshold"):
        value = args.pop(key)
        if value is not None:
            if config["model"] != "strokeflow_ic" or not math.isfinite(value):
                parser.error("evaluation overrides require finite StrokeFlow settings")
            if key == "nfe" and value < 1:
                parser.error("eval-nfe must be positive")
            if key in ("cfg_text", "cfg_style"):
                config.pop("cfg_sweep", None)
            config.setdefault("sampling", {})[key] = value
    if args["eval_k"] is not None and config.get("sweep_k"):
        config["sweep_k"] = [args["eval_k"]]
    cfg = dict(
        seed=42,
        device=default_device(),
        output_root=".",
        amp_bf16=True,
        split="val",
        eval_k=5,
        train_k=5,
        lr=0.0003,
        log_every=10,
        data_dir="data/processed/brush",
        eval_dir="checkpoints/eval",
        no_ledger=False,
        eval_only=False,
        min_style_top1=0.85,
        character_dropout=not (args["cache_dir"] or config.get("cache_dir")),
        pretrain_synthetic_steps=0,
        pretrain_synthetic_writers=5000,
        widened_synthetic_style=False,
        ema_decay=0.0,
        oracle_duration_diag=False,
    )
    cfg.update(config)
    cfg.update({k: v for k, v in args.items() if v is not None})
    name = cfg["exp_id"]
    if not valid_exp_id(name):
        parser.error("invalid or reserved experiment ID")
    if cfg["eval_only"] and not cfg.get("init_checkpoint"):
        parser.error("--eval-only requires --init-checkpoint")
    if not 0 <= cfg["min_style_top1"] <= 1:
        parser.error("min_style_top1 must be between 0 and 1")
    if not 0 <= cfg["ema_decay"] < 1:
        parser.error("ema_decay must be in [0, 1)")
    if cfg.get("kill_step") and not cfg.get("model_args", {}).get("num_train_writers"):
        parser.error("kill_step requires a writer classifier")
    for key in (
        "max_steps",
        "eval_k",
        "max_eval_writers",
        "max_targets_per_writer",
        "train_k",
        "lr",
        "batch_size",
        "micro_batch_size",
        "log_every",
        "budget_minutes",
        "pretrain_synthetic_writers",
        "kill_step",
    ):
        if key in cfg and cfg[key] <= 0:
            parser.error(f"{key} must be positive")
    if cfg.get("warmup_steps", 0) < 0 or cfg.get("audit_every", 0) < 0:
        parser.error("warmup_steps and audit_every must be nonnegative")
    if cfg["pretrain_synthetic_steps"] < 0 or (
        cfg.get("pretrain_minutes")
        and not 0 < cfg["pretrain_minutes"] < cfg.get("budget_minutes", 0)
    ):
        parser.error("invalid pretraining budget")
    if cfg.get("cfg_sweep"):
        if cfg.get("sweep_k") or cfg["model"] != "strokeflow_ic":
            parser.error("guidance sweeps require a single-K StrokeFlow experiment")
        for pair in cfg["cfg_sweep"]:
            if len(pair) != 2 or not all(math.isfinite(x) for x in pair):
                parser.error("cfg_sweep expects pairs of finite text and style scales")
    if not cfg["eval_only"] and "max_steps" not in cfg and "budget_minutes" not in cfg:
        parser.error("provide a training budget or --max-steps")
    return cfg


def load_evaluators(cfg, splits):
    def load(name):
        data = torch.load(
            Path(cfg["eval_dir"]) / f"{name}.pt", map_location="cpu", weights_only=True
        )
        if data["split_hash"] != splits["split_hash"]:
            raise ValueError(f"{name} split hash mismatch")
        return data

    h, w = load("htr"), load("writer")
    vocab = CharVocab(h["tokens"][2:])
    if vocab.tokens != h["tokens"] or set(w["writer_ids"]) != set(splits["train"]):
        raise ValueError("incompatible evaluator metadata")
    htr = OnlineCTCHTR(vocab)
    writer = OnlineWriterEncoder(len(w["writer_ids"]))
    for model, data in ((htr, h), (writer, w)):
        model.load_state_dict(data["state_dict"])
        model.to(cfg["device"]).eval().requires_grad_(False)
    return htr, writer


def synthetic_texts(samples):
    texts = sorted(
        {
            s.text
            for s in samples
            if s.text.strip() and all(c in GLYPHS or c.isspace() for c in s.text)
        }
    )
    if not texts:
        raise ValueError("no training words supported by the synthetic generator")
    return texts


class TrainingPairs:
    """Draw disjoint same-writer pairs. Synthetic writers persist across batches."""

    def __init__(self, samples, cfg):
        groups = defaultdict(list)
        for s in samples:
            if s.text and len(s.points):
                groups[s.writer_id].append(s)
        self.groups = [group for group in groups.values() if len(group) > 1]
        if not self.groups:
            raise ValueError("no training writer has two words")
        self.words = synthetic_texts(samples) if cfg["pretrain_synthetic_steps"] else []
        self.writers = {}
        self.cfg = cfg
        seed = cfg["seed"]
        self.rng = random.Random(seed)
        self.affine = PairConsistentAugmentor(seed)
        self.dropout = CharacterDropoutCurriculum(seed=seed + 1)
        self.noise = DerenderingNoiseAugmentor(seed=seed + 2)

    def draw(self, synthetic, progress):
        k = self.cfg["train_k"]
        for _ in range(100):
            if synthetic:
                i = self.rng.randrange(self.cfg["pretrain_synthetic_writers"])
                if i not in self.writers:
                    self.writers[i] = SyntheticWriterGenerator(
                        self.cfg["seed"] + i,
                        widened_style=self.cfg.get("widened_synthetic_style", False),
                    )
                words = [
                    self.writers[i].generate(self.rng.choice(self.words)) for _ in range(k + 1)
                ]
            else:
                group = self.rng.choice(self.groups)
                words = self.rng.sample(group, min(k + 1, len(group)))
            refs, target = self.affine(words[1:], words[0])
            if self.cfg["character_dropout"]:
                refs, target = self.dropout(refs, target, fraction=0.3 * min(1, progress * 2))
            if refs:
                return self.noise(refs, target)
        raise ValueError("character dropout exhausted training references")


def load_cache(cfg, splits):
    args = cfg["model_args"]
    name = args["representation"]
    directory = Path(cfg["cache_dir"])
    if (directory / name).is_dir():
        directory /= name
    dataset = CachedStrokeDataset(directory, splits=splits)
    if (
        dataset.stats.representation != name
        or (name == "r1_abs" and dataset.step != args.get("step", 0.10))
        or (name == "r2_abs" and dataset.eps != 0.02)
    ):
        raise ValueError("cache does not match requested representation or resolution")
    return dataset


class _CachedDraws:
    def __init__(self, cfg):
        self.k = cfg["train_k"]
        self.size = cfg.get("micro_batch_size", cfg["batch_size"])
        self.pending = []
        self.rng = random.Random(cfg["seed"])
        self.dropout = (
            CharacterDropoutCurriculum(seed=cfg["seed"] + 1) if cfg["character_dropout"] else None
        )

    def draw(self, synthetic, progress):
        rng = self.rng
        for _ in range(100):
            group, target = self._next_pair()
            refs = [s for s in rng.sample(group, min(self.k + 1, len(group))) if s is not target][
                : self.k
            ]
            if self.dropout:
                refs, target = self.dropout(refs, target, fraction=0.3 * min(1, progress * 2))
            if refs:
                break
        else:
            raise ValueError("character dropout exhausted cached references")
        return affine_pair(
            refs,
            target,
            slant=rng.uniform(-10, 10),
            sx=rng.uniform(0.9, 1.1),
            sy=rng.uniform(0.9, 1.1),
        )


class CachedPairs(_CachedDraws):
    """Keep full transcripts, reserving the fixed reference budget even for long prompts."""

    def __init__(self, dataset, splits, cfg, max_target_len):
        super().__init__(cfg)
        groups = defaultdict(list)
        allowed = set(splits["train"])
        for s in dataset:
            if s.writer_id in allowed and s.text and len(s.pen):
                groups[s.writer_id].append(s)
        # Group similar target lengths so padding costs at most 31 tokens.
        # Equal total mass per writer preserves writer-uniform sampling.
        buckets = defaultdict(list)
        for group in groups.values():
            targets = [s for s in group if len(s.pen) <= max_target_len]
            if len(group) > 1:
                for target in targets:
                    buckets[(len(target.pen) - 1) // 32].append((group, target, 1 / len(targets)))
        if not buckets:
            raise ValueError("no eligible cached training pairs")
        self.buckets = []
        self.weights = []
        for rows in buckets.values():
            cumulative = list(accumulate(weight for _, _, weight in rows))
            self.buckets.append((rows, cumulative))
            self.weights.append(cumulative[-1])

    def _next_pair(self):
        if not self.pending:
            rows, weights = self.rng.choices(self.buckets, self.weights)[0]
            self.pending = self.rng.choices(rows, cum_weights=weights, k=self.size)
        group, target, _ = self.pending.pop()
        return group, target


class SyntheticPairs(_CachedDraws):
    """Fit a bounded pool on first use of each synthetic identity."""

    def __init__(self, samples, dataset, cfg, cap):
        super().__init__(cfg)
        self.texts = synthetic_texts(samples)
        self.cfg, self.cap = cfg, cap
        self.fit = partial(
            fit_stroke,
            representation=dataset.stats.representation,
            w_bar=dataset.stats.w_bar,
            step=dataset.step,
            eps=dataset.eps,
        )
        self.cache = {}

    def _writer(self, i):
        seed = self.cfg["seed"] + i
        writer = SyntheticWriterGenerator(
            seed, widened_style=self.cfg.get("widened_synthetic_style", False)
        )
        rng = random.Random(seed)
        group = []
        targets = []
        # Keep long phrases as references, but always reserve room for a target.
        size = min(self.k + 1, 8)
        for _ in range(100):
            sample = self.fit(writer.generate(rng.choice(self.texts)))
            if len(sample.pen) <= self.cap:
                targets.append(sample)
            elif not targets and len(group) == size - 1:
                continue
            group.append(sample)
            if len(group) == size:
                return group, targets
        raise ValueError("no eligible synthetic targets within the token budget")

    def _next_pair(self):
        if not self.pending:
            i = self.rng.randrange(self.cfg["pretrain_synthetic_writers"])
            if i not in self.cache:
                self.cache[i] = self._writer(i)
            group, targets = self.cache[i]
            # Two distinct queries per writer amortize cold fits and provide
            # same-writer positives for the contrastive loss.
            for target in self.rng.sample(targets, min(2, len(targets))):
                self.pending.append((group, target))
        return self.pending.pop()


def synthetic_pairs(samples, dataset, cfg, cap):
    """Create the synthetic source without fitting any strokes until the first draw."""
    return SyntheticPairs(samples, dataset, cfg, cap)


class EMA:
    """Shadow generator parameters. Preserve the latest BatchNorm buffers."""

    def __init__(self, model, decay):
        self.decay = decay
        self.params = dict(model.named_parameters())
        self.shadow = {name: p.detach().clone() for name, p in self.params.items()}

    @torch.no_grad()
    def update(self, step):
        decay = min(self.decay, (1 + step) / (10 + step))
        torch._foreach_lerp_(list(self.shadow.values()), list(self.params.values()), 1 - decay)

    @contextmanager
    def average_parameters(self):
        with torch.no_grad():
            saved = [p.detach().clone() for p in self.params.values()]
            torch._foreach_copy_(list(self.params.values()), list(self.shadow.values()))
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(list(self.params.values()), saved)


def cosine_lr(base, step, steps, warmup):
    """Zero-based optimizer step, with linear warmup and a cosine decay."""
    warmup = min(warmup, steps)
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))


def train(model, pairs, cfg, *, audit=None, on_log=None, pretrain_pairs=None, ema=None):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    size = cfg["batch_size"]
    micro = cfg.get("micro_batch_size", size)
    limit = cfg.get("max_steps")
    total_minutes = cfg.get("budget_minutes")
    pre_minutes = cfg.get("pretrain_minutes", 0)
    pre_steps = cfg["pretrain_synthetic_steps"]
    if limit and pre_steps:
        pre_steps = min(pre_steps, limit // 2)
    device = cfg["device"]
    mps_dtype = None
    if cfg["model"] == "strokeflow_ic":
        if cfg.get("amp_fp16"):
            mps_dtype = torch.float16
        elif cfg.get("amp_bf16", True):
            mps_dtype = torch.bfloat16
    prepare = model.prepare_cached_batch if cfg.get("cache_dir") else model.prepare_batch
    started = timestamp(device)
    step = 0
    brush_indices = model.writer_indices
    classifier = model.style_encoder.classifier
    with ThreadPoolExecutor(max_workers=1) as pool:
        for synthetic in (True, False):
            if synthetic and not pre_steps:
                continue
            minutes = pre_minutes if synthetic else (total_minutes or 0) - pre_minutes
            steps = pre_steps if synthetic else (limit - step if limit else None)
            phase = "synthetic" if synthetic else "brush"
            if pre_steps and classifier is not None:
                # Synthetic IDs have no correspondence to the frozen BRUSH IDs.
                model.writer_indices = {} if synthetic else brush_indices
                if synthetic:
                    head = torch.nn.Linear(
                        classifier.in_features, cfg["pretrain_synthetic_writers"], bias=False
                    ).to(device)
                    model.style_encoder.classifier = head
                    optimizer.add_param_group({"params": head.parameters()})
                else:
                    model.style_encoder.classifier = classifier
            source = pretrain_pairs if synthetic and pretrain_pairs is not None else pairs
            start = timestamp(device)
            i = 0
            while steps is None or i < steps:
                elapsed = perf_counter() - start
                if i and minutes and elapsed >= 60 * minutes:
                    break
                progress = max(
                    i / steps if steps else 0, elapsed / (60 * minutes) if minutes else 0
                )
                if limit and "warmup_steps" in cfg:
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = cosine_lr(cfg["lr"], step, limit, cfg["warmup_steps"])
                optimizer.zero_grad(set_to_none=True)
                check_style = step + 1 == cfg.get("kill_step")
                log_step = (
                    check_style or i == 0 or (i + 1) % cfg["log_every"] == 0 or i + 1 == steps
                )
                logs = defaultdict(float)
                micro_groups = [
                    [source.draw(synthetic, progress) for _ in range(min(micro, size - off))]
                    for off in range(0, size, micro)
                ]
                next_fut = pool.submit(prepare, micro_groups[0])
                for idx, group in enumerate(micro_groups):
                    batch = next_fut.result()
                    if idx + 1 < len(micro_groups):
                        next_fut = pool.submit(prepare, micro_groups[idx + 1])
                    n = len(group)
                    with autocast(device, cfg.get("amp_bf16", True), mps_dtype=mps_dtype):
                        terms = (
                            model.loss(batch, step=i)
                            if classifier is not None
                            else model.loss(batch)
                        )
                    (terms["loss"] * (n / size)).backward()
                    if log_step:
                        for key, value in terms.items():
                            logs[key] += value.detach() * (n / size)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                if ema is not None:
                    ema.update(step)
                step += 1
                i += 1
                if log_step:
                    values = dict(zip(logs, torch.stack(list(logs.values())).tolist()))
                    if on_log:
                        on_log(step, values)
                    print(
                        json.dumps(
                            dict(
                                phase=phase,
                                lr=optimizer.param_groups[0]["lr"],
                                step=step,
                                iterations_per_sec=i / (timestamp(device) - start),
                                **values,
                            ),
                            allow_nan=False,
                        ),
                        flush=True,
                    )
                    if check_style and values["style_train_top1"] < cfg["min_style_top1"]:
                        raise RuntimeError(
                            f"style kill rule at step {step}: style_train_top1="
                            f"{values['style_train_top1']:.4f} < {cfg['min_style_top1']:.4f}"
                        )
                if audit and cfg.get("audit_every") and step % cfg["audit_every"] == 0:
                    # Evaluation re-seeds sampling. Preserve the training noise/window stream.
                    devices = [] if device == "cpu" else [0]
                    with torch.random.fork_rng(devices=devices, device_type=cfg["device"]):
                        with ema.average_parameters() if ema is not None else nullcontext():
                            audit(step)
                    model.train()
    return step, timestamp(device) - started


def evaluation_groups(manifest, allowed, lookup, k, cfg):
    groups = {}
    for row in manifest:
        if row["k"] != k:
            continue
        wid = row["writer_id"]
        ids = row["reference_ids"]
        queries = [t["sample_id"] for t in row["targets"]]
        if (
            wid not in allowed
            or wid in groups
            or len(ids) != k
            or not queries
            or len(set(ids + queries)) != k + len(queries)
        ):
            raise ValueError("invalid K-shot manifest")
        refs = [lookup[wid, i] for i in ids]
        targets = [lookup[wid, i] for i in queries[: cfg.get("max_targets_per_writer")]]
        groups[wid] = (refs, targets)
    if not groups:
        raise ValueError(f"no frozen targets for K={k}")
    return list(groups.values())[: cfg.get("max_eval_writers")]


def score(model, groups, evaluators, cfg, adapt, train_time, grid, *, cache=None):
    htr, writer = evaluators
    cases, gallery, rows, indices = [], [], [], []
    infer_time = adapt_time = 0
    device = cfg["device"]
    bf16 = cfg.get("amp_bf16", True)
    diagnose = cfg.get("oracle_duration_diag", False) and cfg.get("split", "val") == "val"
    oracle = [] if diagnose else None
    model.eval()
    for i, (refs, targets) in enumerate(groups):
        gallery.extend(refs)
        # LoRA repeatedly tokenizes each prompt. Reuse the exact fitted geometry
        # for aligned samples, keeping raw references for the frozen evaluators.
        prompt = [
            cache[s.writer_id, s.sample_id]
            if cache is not None and s.char_ids is not None
            else align_reference(s, htr)
            for s in refs
        ]
        seed = cfg["seed"] + i
        torch.manual_seed(seed)
        context = (
            adapt_writer_lora(
                model,
                prompt,
                steps=cfg.get("tta_steps", 100),
                rank=cfg.get("tta_rank", 4),
                lr=cfg.get("tta_lr", 1e-3),
                prior_weight=cfg.get("tta_prior_weight", 1e-2),
                amp_bf16=bf16,
            )
            if adapt
            else nullcontext()
        )
        start = timestamp(device)
        with context:
            if adapt:
                adapt_time += timestamp(device) - start
            # Match the noise draws for the two arms, independent of adaptation.
            torch.manual_seed(seed + 100000)
            if grid and i < 6:
                indices.append(len(cases))
                rows.append(
                    dict(
                        reference=refs[0],
                        writer_id=refs[0].writer_id,
                        k=len(refs),
                        appearance=AppearanceProfile(**refs[0].meta.get("appearance", {})),
                    )
                )
            start = timestamp(device)
            with autocast(device, bf16):
                generated = model.sample_many(
                    prompt, [s.text for s in targets], **cfg.get("sampling", {})
                )
            cases.extend(EvalCase(g, t) for g, t in zip(generated, targets, strict=True))
            infer_time += timestamp(device) - start
            if diagnose:
                durations = []
                for target in targets:
                    if cache is not None:
                        ids = cache[target.writer_id, target.sample_id].char_ids
                    else:
                        _, ids = encode(target, model.representation, model.stats, model.step)
                    durations.append(compute_char_durations(ids, len(target.text)))
                torch.manual_seed(seed + 100000)
                with autocast(device, bf16):
                    oracle.extend(
                        model.sample_many(
                            prompt,
                            [s.text for s in targets],
                            oracle_durations=durations,
                            **cfg.get("sampling", {}),
                        )
                    )
    result = evaluate(
        cases,
        gallery,
        htr,
        writer,
        batch_size=cfg.get("eval_batch_size", 8),
        audit_indices=indices,
        oracle_samples=oracle,
    )
    if grid:
        metrics, details = result
        for row, index, detail in zip(rows, indices, details, strict=True):
            row.update(generated=cases[index].generated, held_out=cases[index].held_out, **detail)
        save_audit_grid(rows, grid)
    else:
        metrics = result
    if model.absolute:
        drift = [math.dist(c.generated.points[-1, :2], c.held_out.points[-1, :2]) for c in cases]
        metrics["endpoint_drift"] = sum(drift) / len(drift)
    metrics.update(
        train_time_s=train_time,
        infer_chars_per_sec=sum(len(c.held_out.text) for c in cases) / infer_time,
        adaptation_time_s=adapt_time,
        queries=len(cases),
        writers=len(groups),
    )
    return metrics


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plot_curve(curve, output, rank=4):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 4), layout="constrained")
    for ax, key, title in zip(
        fig.subplots(1, 2),
        ("cer_unseen", "writer_cos_sim"),
        ("Unseen CER", "Writer cosine similarity"),
    ):
        for arm, label in (("icl", "ICL"), ("lora", f"LoRA-{rank}")):
            ax.plot([r["k"] for r in curve], [r[arm][key] for r in curve], marker="o", label=label)
        ax.set(xlabel="Reference words (K)", ylabel=title, xticks=[r["k"] for r in curve])
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(output / "adaptation_curve.png", dpi=160)


def load_initial_weights(model, cfg, saved=None):
    """Warm-start the generator only, retaining this run's evaluation settings."""
    if saved is None:
        saved = torch.load(cfg["init_checkpoint"], map_location="cpu", weights_only=True)
    if saved["split_hash"] != cfg["split_hash"]:
        raise ValueError("checkpoint split hash mismatch")
    if saved["tokens"] != model.vocab.tokens:
        raise ValueError("checkpoint vocabulary mismatch")
    source = saved.get("config", {})
    if source.get("model", cfg["model"]) != cfg["model"]:
        raise ValueError("checkpoint generator mismatch")
    args = source.get("model_args", {})
    if args.get("representation", model.representation) != model.representation:
        raise ValueError("checkpoint representation mismatch")
    state = (
        saved["ema_state_dict"]
        if cfg.get("eval_only") and "ema_state_dict" in saved
        else saved["state_dict"]
    )
    if model.absolute:
        for key in ("stats_mean", "stats_std", "w_bar"):
            if not torch.allclose(state[key], getattr(model, key).cpu()):
                raise ValueError("checkpoint normalization mismatch")
    model.load_state_dict(state, strict=True)


def main():
    cfg = parse_args()
    exp_id = cfg["exp_id"]
    configure_device(cfg["device"])
    root = Path(cfg["output_root"])
    output = root / "outputs" / exp_id
    checkpoint = root / "checkpoints" / exp_id
    ledger = root / "experiments/ledger.jsonl"
    if (
        output.exists()
        or (not cfg["eval_only"] and checkpoint.exists())
        or (
            ledger.exists()
            and any(
                json.loads(line)["exp_id"] == exp_id for line in ledger.read_text().splitlines()
            )
        )
    ):
        raise ValueError("experiment already exists, choose a new --exp-id")
    splits, lookup, manifests = load_frozen_dataset(cfg["data_dir"])
    cfg["split_hash"] = splits["split_hash"]
    evaluators = load_evaluators(cfg, splits)
    split = cfg["split"]
    ks = cfg.get("sweep_k", [cfg["eval_k"]])
    groups = {k: evaluation_groups(manifests[split], splits[split], lookup, k, cfg) for k in ks}
    train_data = [s for s in lookup.values() if s.writer_id in splits["train"]]
    torch.manual_seed(cfg["seed"])
    vocab = CharVocab(train_data)
    generator = {"strokeflow_ic": StrokeFlowIC, "mdn_baseline": MDNBaseline}[cfg["model"]]
    options = cfg.get("model_args", {}).copy()
    saved = None
    if cfg["eval_only"]:
        # The selected checkpoint may use the other reference architecture.
        saved = torch.load(cfg["init_checkpoint"], map_location="cpu", weights_only=True)
        options = saved.get("config", {}).get("model_args", options).copy()
        cfg["checkpoint_model_args"] = options.copy()
    dataset = load_cache(cfg, splits) if cfg.get("cache_dir") else None
    if dataset is not None:
        options["stats"] = dataset.stats
    model = generator(vocab, **options).to(cfg["device"])
    model.writer_indices = {writer: i for i, writer in enumerate(splits["train"])}
    if cfg.get("init_checkpoint"):
        load_initial_weights(model, cfg, saved)
        del saved
    print(
        f"{generator.__name__} parameters = {sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )
    score_arm = partial(score, model, cache=dataset)
    output.mkdir(parents=True)
    snapshot = output / "config.yaml"
    snapshot.write_text(yaml.safe_dump(cfg, sort_keys=True))

    def audit(step):
        subset = [(refs, targets[:1]) for refs, targets in groups[ks[0]][:6]]
        metrics = score_arm(subset, evaluators, cfg, False, 0, output / f"audit_{step:06d}.png")
        write_json(output / f"audit_{step:06d}.json", metrics)

    train_time = 0.0
    if not cfg["eval_only"]:
        pretrain_pairs = None
        if dataset is None:
            pairs = TrainingPairs(train_data, cfg)
        else:
            pairs = CachedPairs(dataset, splits, cfg, model.max_target_len)
            if cfg["pretrain_synthetic_steps"] and cfg.get("max_steps", 2) > 1:
                pretrain_pairs = synthetic_pairs(train_data, dataset, cfg, model.max_target_len)
        checkpoint.mkdir(parents=True)
        ema = EMA(model, cfg["ema_decay"]) if cfg["ema_decay"] else None
        steps, train_time = train(
            model, pairs, cfg, audit=audit, pretrain_pairs=pretrain_pairs, ema=ema
        )
        weights = dict(state_dict=model.state_dict())
        if ema is not None:
            weights["ema_state_dict"] = model.state_dict() | ema.shadow
        torch.save(
            dict(
                **weights,
                tokens=vocab.tokens,
                config=cfg,
                steps=steps,
                split_hash=splits["split_hash"],
            ),
            checkpoint / "model.pt",
        )
        if ema is not None:
            model.load_state_dict(weights["ema_state_dict"])
    grid = output / "audit_grid.png"
    if cfg.get("sweep_k"):
        curve = []
        primary = cfg["eval_k"] if cfg["eval_k"] in ks else ks[0]
        for k in ks:
            icl = score_arm(groups[k], evaluators, cfg, False, train_time, None)
            lora = score_arm(
                groups[k], evaluators, cfg, True, train_time, grid if k == primary else None
            )
            curve.append(dict(k=k, icl=icl, lora=lora))
            write_json(output / "adaptation_curve.json", curve)
        plot_curve(curve, output, cfg.get("tta_rank", 4))
        metrics = curve[ks.index(primary)]["lora"].copy()
        for row in curve:
            for arm in ("icl", "lora"):
                metrics.update({f"k{row['k']}_{arm}_{key}": v for key, v in row[arm].items()})
    else:
        metrics = score_arm(groups[ks[0]], evaluators, cfg, False, train_time, grid)
        if cfg.get("cfg_sweep"):
            sampling = cfg["sampling"]
            primary = (sampling["cfg_text"], sampling["cfg_style"])
            results = {primary: metrics.copy()}
            for text, style in cfg["cfg_sweep"]:
                if (text, style) not in results:
                    variant = cfg | {"sampling": dict(sampling, cfg_text=text, cfg_style=style)}
                    results[text, style] = score_arm(
                        groups[ks[0]], evaluators, variant, False, train_time, None
                    )
            for (text, style), values in results.items():
                metrics.update({f"cfg_{text:g}_{style:g}_{k}": v for k, v in values.items()})
    write_json(output / "metrics.json", metrics)
    if not cfg["no_ledger"]:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        append_ledger_row(
            exp_id,
            commit,
            snapshot.relative_to(root),
            splits["split_hash"],
            metrics,
            grid.relative_to(root),
            ledger,
        )
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
