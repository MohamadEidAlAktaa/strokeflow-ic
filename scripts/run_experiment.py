"""Train one Fable arm, score the frozen K-shot prompts and record its artifacts."""

import argparse
import json
import math
import os
import random
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import partial
from itertools import accumulate
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from handwriting.data.augment import (
    CharacterDropoutCurriculum,
    DerenderingNoiseAugmentor,
    PairConsistentAugmentor,
)
from handwriting.data.brush import load_frozen_dataset
from handwriting.data.cache import CachedStrokeDataset, affine_pair, derender_noise, fit_stroke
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
    parser.add_argument("--split", "--eval-split", choices=["val", "test"])
    parser.add_argument("--exp-id")
    parser.add_argument("--data-dir")
    parser.add_argument("--eval-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--extra-cache-dirs", nargs="+")
    parser.add_argument("--output-root")
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--save-every", type=int)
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
        derender_noise_target_prob=0.0,
        derender_noise_jitter_std=0.012,
        derender_noise_split_prob=0.06,
        derender_noise_handle_noise=0.02,
        save_every=0,
        resume_checkpoint=None,
        oracle_duration_diag=False,
    )
    cfg.update(config)
    if "eval_split" in config:
        cfg["split"] = config["eval_split"]
    cfg.update({k: v for k, v in args.items() if v is not None})
    if cfg["split"] not in ("val", "test"):
        parser.error("eval_split must be val or test")
    if cfg.get("extra_cache_dirs") and not cfg.get("cache_dir"):
        parser.error("extra_cache_dirs requires a primary cache_dir")
    name = cfg["exp_id"]
    if not valid_exp_id(name):
        parser.error("invalid or reserved experiment ID")
    if cfg["eval_only"] and not cfg.get("init_checkpoint"):
        parser.error("--eval-only requires --init-checkpoint")
    if cfg["eval_only"] and cfg["resume_checkpoint"]:
        parser.error("cannot resume an evaluation-only run")
    if type(cfg["save_every"]) is not int or cfg["save_every"] < 0:
        parser.error("save_every must be a nonnegative integer")
    if not 0 <= cfg["min_style_top1"] <= 1:
        parser.error("min_style_top1 must be between 0 and 1")
    if not 0 <= cfg["ema_decay"] < 1:
        parser.error("ema_decay must be in [0, 1)")
    if cfg.get("kill_step") and not (
        cfg.get("model_args", {}).get("num_train_writers") or cfg.get("auto_num_train_writers")
    ):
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

    def _writer(self, i):
        if i not in self.writers:
            self.writers[i] = SyntheticWriterGenerator(
                self.cfg["seed"] + i,
                widened_style=self.cfg.get("widened_synthetic_style", False),
            )
        return self.writers[i]

    def state_dict(self):
        return dict(
            rng=self.rng.getstate(),
            affine=self.affine.rng.bit_generator.state,
            dropout=self.dropout.rng.bit_generator.state,
            noise=self.noise.rng.bit_generator.state,
            writers={i: (w.count, w.rng.bit_generator.state) for i, w in self.writers.items()},
        )

    def load_state_dict(self, state):
        self.rng.setstate(state["rng"])
        self.affine.rng.bit_generator.state = state["affine"]
        self.dropout.rng.bit_generator.state = state["dropout"]
        self.noise.rng.bit_generator.state = state["noise"]
        for i, (count, rng) in state["writers"].items():
            writer = self._writer(i)
            writer.count, writer.rng.bit_generator.state = count, rng

    def draw(self, synthetic, progress):
        k = self.cfg["train_k"]
        for _ in range(100):
            if synthetic:
                i = self.rng.randrange(self.cfg["pretrain_synthetic_writers"])
                writer = self._writer(i)
                words = [writer.generate(self.rng.choice(self.words)) for _ in range(k + 1)]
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


def _extra_train_writers(dataset, primary, seen):
    """Validate shared normalization and restrict extras to their training partition."""
    stats, base = dataset.stats, primary.stats
    resolution = "step" if base.representation == "r1_abs" else "eps"
    if (
        stats.representation != base.representation
        or stats.w_bar != base.w_bar
        or not np.array_equal(stats.mean, base.mean)
        or not np.array_equal(stats.std, base.std)
        or getattr(dataset, resolution) != getattr(primary, resolution)
    ):
        raise ValueError("extra cache normalization or resolution mismatch")
    present = {s.writer_id for s in dataset}
    if seen & present:
        raise ValueError("duplicate writer ID across corpora, prefix extra writer IDs")
    seen.update(present)
    train = dataset.train_writers & present
    path = dataset.directory / "splits.json"
    if path.exists():
        partition = json.loads(path.read_text())
        allowed = set(partition["train"])
        held_out = set(partition.get("val", ())) | set(partition.get("test", ()))
        if allowed & held_out or not (allowed & present) <= train:
            raise ValueError("extra cache split mismatch")
        train &= allowed
    return sorted(train)


class _CachedCorpora:
    """Resolve the writer order once, before sizing the classifier and sampling pairs."""

    def __init__(self, dataset, splits, cfg):
        if (
            isinstance(dataset, (list, tuple))
            and dataset
            and isinstance(dataset[0], CachedStrokeDataset)
        ):
            primary, *extras = dataset
        else:
            primary = dataset
            extras = [CachedStrokeDataset(path) for path in cfg.get("extra_cache_dirs") or ()]
        self.datasets = [primary, *extras]
        self.writer_ids = list(splits["train"])
        seen = set(self.writer_ids).union(splits.get("val", ()), splits.get("test", ()))
        for ds in extras:
            self.writer_ids.extend(_extra_train_writers(ds, primary, seen))


class _CachedDraws:
    def __init__(self, cfg):
        self.k = cfg.get("train_k", 5)
        self.k_min, self.k_max = cfg.get("train_k_min"), cfg.get("train_k_max")
        if self.k_min is not None or self.k_max is not None:
            if (
                not all(type(k) is int for k in (self.k_min, self.k_max))
                or not 1 <= self.k_min <= self.k_max
            ):
                raise ValueError("require 1 <= train_k_min <= train_k_max")
        self.noise_prob = cfg.get("derender_noise_prob", 0.0)
        self.target_noise_prob = cfg.get("derender_noise_target_prob", 0.0)
        if not (0 <= self.noise_prob <= 1 and 0 <= self.target_noise_prob <= 1):
            raise ValueError("derender noise probabilities must be in [0, 1]")
        self.noise_args = {
            key: cfg[f"derender_noise_{key}"]
            for key in ("jitter_std", "split_prob", "handle_noise")
            if f"derender_noise_{key}" in cfg
        }
        self.size = cfg.get("micro_batch_size") or cfg["batch_size"]
        self.pending = []
        self.rng = random.Random(cfg["seed"])
        self.noise_rng = random.Random(cfg["seed"] + 2)
        self.dropout = (
            CharacterDropoutCurriculum(seed=cfg["seed"] + 1)
            if cfg.get("character_dropout")
            else None
        )

    def state_dict(self):
        return dict(
            rng=self.rng.getstate(),
            noise=self.noise_rng.getstate(),
            dropout=self.dropout.rng.bit_generator.state if self.dropout else None,
            pending=self.pending,
        )

    def load_state_dict(self, state):
        self.rng.setstate(state["rng"])
        self.noise_rng.setstate(state["noise"])
        if self.dropout:
            self.dropout.rng.bit_generator.state = state["dropout"]
        self.pending = state["pending"]

    def draw(self, synthetic, progress):
        rng = self.rng
        for _ in range(100):
            group, target = self._next_pair()
            k = self.k if self.k_min is None else rng.randint(self.k_min, self.k_max)
            refs = [s for s in rng.sample(group, min(k + 1, len(group))) if s is not target][:k]
            if self.dropout:
                refs, target = self.dropout(refs, target, fraction=0.3 * min(1, progress * 2))
            if refs:
                break
        else:
            raise ValueError("character dropout exhausted cached references")
        refs, target = affine_pair(
            refs,
            target,
            slant=rng.uniform(-10, 10),
            sx=rng.uniform(0.9, 1.1),
            sy=rng.uniform(0.9, 1.1),
        )
        # Reference corruption must not change subsequent targets or affine draws.
        rng = self.noise_rng
        if self.noise_prob:
            refs = [
                derender_noise(r, rng, **self.noise_args) if rng.random() < self.noise_prob else r
                for r in refs
            ]
        if self.target_noise_prob and rng.random() < self.target_noise_prob:
            target = derender_noise(target, rng, **self.noise_args)
        return refs, target


def _disjoint_targets(group, max_target_len):
    """Exclude any phrase that contains the held-out ink, in either direction."""
    if not any(s.word_ids for s in group):
        for target in group:
            if len(target.pen) <= max_target_len:
                yield target, ()
        return

    by_word = defaultdict(set)
    for s in group:
        for word_id in s.word_ids or (s.sample_id,):
            by_word[word_id].add(s.sample_id)
    for target in group:
        if len(target.pen) > max_target_len:
            continue
        overlap = set()
        for word_id in target.word_ids or (target.sample_id,):
            overlap.update(by_word[word_id])
        overlap.discard(target.sample_id)
        if len(overlap) < len(group) - 1:
            yield target, overlap


def _buckets(groups, weights, max_target_len):
    """Choose one length bucket per microbatch, with equal mass per writer before weighting."""
    buckets = defaultdict(list)
    for writer, group in groups.items():
        if len(group) < 2 or not weights[writer]:
            continue
        targets = list(_disjoint_targets(group, max_target_len))
        for target, overlap in targets:
            buckets[(len(target.pen) - 1) // 32].append(
                (group, target, overlap, weights[writer] / len(targets))
            )
    if not buckets:
        raise ValueError("no eligible cached training pairs")
    choices = [(rows, list(accumulate(row[-1] for row in rows))) for rows in buckets.values()]
    return choices, [cumulative[-1] for _, cumulative in choices]


class CachedPairs(_CachedDraws):
    """Sample disjoint same-writer pairs from the primary and optional extra caches."""

    def __init__(self, dataset=None, splits=None, cfg=None, max_target_len=None, *, datasets=None):
        super().__init__(cfg)
        corpora = dataset if datasets is None else datasets
        if not isinstance(corpora, _CachedCorpora):
            corpora = _CachedCorpora(corpora, splits, cfg)
        datasets = corpora.datasets
        self.train_writer_ids = corpora.writer_ids
        allowed = set(self.train_writer_ids)
        weights = cfg.get("corpus_weights")
        if weights is None:
            weights = [1.0] * len(datasets)
        if len(weights) != len(datasets) or not all(math.isfinite(w) and w >= 0 for w in weights):
            raise ValueError("expected one nonnegative weight per corpus including primary")
        self.finetune = cfg.get("finetune_only_primary_frac", 0.0)
        if not 0 <= self.finetune <= 1:
            raise ValueError("finetune_only_primary_frac must be in [0, 1]")
        groups, writer_weights = defaultdict(list), {}
        cvl = set()
        for ds, weight in zip(datasets, weights, strict=True):
            directory = getattr(ds, "directory", None)
            is_cvl = directory is not None and directory.name.lower().startswith("cvl")
            for s in ds:
                if s.writer_id in allowed and s.text and len(s.pen):
                    groups[s.writer_id].append(s)
                    writer_weights[s.writer_id] = weight
                    if is_cvl or str(s.writer_id).lower().startswith("cvl_"):
                        cvl.add(s.writer_id)
        self.mixed = _buckets(groups, writer_weights, max_target_len)
        self.primary = self.mixed
        if self.finetune and cvl:
            primary = {w: g for w, g in groups.items() if w not in cvl}
            self.primary = _buckets(primary, writer_weights, max_target_len)
        self.active = self.mixed

    def state_dict(self):
        return super().state_dict() | {"primary": self.active is self.primary}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.active = self.primary if state["primary"] else self.mixed

    def draw(self, synthetic, progress):
        active = self.primary if self.finetune and progress >= 1 - self.finetune else self.mixed
        if active is not self.active:
            self.pending.clear()
            self.active = active
        return super().draw(synthetic, progress)

    def _next_pair(self):
        buckets, masses = self.active
        if not self.pending:
            # Keep only indices in the resume file, never the underlying corpus.
            bucket = self.rng.choices(range(len(buckets)), masses)[0]
            rows, weights = buckets[bucket]
            indices = self.rng.choices(range(len(rows)), cum_weights=weights, k=self.size)
            self.pending = [(bucket, index) for index in indices]
        bucket, index = self.pending.pop()
        rows, _ = buckets[bucket]
        group, target, overlap, _ = rows[index]
        if overlap:
            group = [s for s in group if s.sample_id not in overlap]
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
        size = self.k_max + 1 if self.k_max is not None else min(self.k + 1, 8)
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

    def _cached_writer(self, i):
        if i not in self.cache:
            self.cache[i] = self._writer(i)
        return self.cache[i]

    def _next_pair(self):
        if not self.pending:
            i = self.rng.randrange(self.cfg["pretrain_synthetic_writers"])
            _, targets = self._cached_writer(i)
            # Two distinct queries per writer amortize cold fits and provide
            # same-writer positives for the contrastive loss.
            for index in self.rng.sample(range(len(targets)), min(2, len(targets))):
                self.pending.append((i, index))
        i, index = self.pending.pop()
        group, targets = self._cached_writer(i)
        return group, targets[index]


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


def _atomic_save(data, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def _weights(model, cfg, step, ema, classifier=None):
    state = model.state_dict()
    if classifier is not None:
        # Inference always uses the real writer head, even during synthetic pretraining.
        state["style_encoder.classifier.weight"] = classifier.weight.detach()
    weights = dict(
        state_dict=state,
        tokens=model.vocab.tokens,
        config=cfg,
        steps=step,
        split_hash=cfg["split_hash"],
    )
    if ema is not None:
        weights["ema_state_dict"] = state | ema.shadow
    return weights


def _rng_state(source):
    # Store NumPy's MT19937 array as plain integers for weights_only loading.
    kind, keys, *rest = np.random.get_state()
    state = dict(
        python=random.getstate(),
        numpy=(kind, keys.tolist(), *rest),
        torch=torch.get_rng_state(),
        pairs=source.state_dict(),
    )
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state, source):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    source.load_state_dict(state["pairs"])


def train(
    model,
    pairs,
    cfg,
    *,
    audit=None,
    on_log=None,
    pretrain_pairs=None,
    ema=None,
    on_save=None,
    resume=None,
    checkpoint=None,
):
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
    train_indices = model.writer_indices
    classifier = model.style_encoder.classifier
    head = None
    if pre_steps and classifier is not None:
        head = torch.nn.Linear(
            classifier.in_features, cfg["pretrain_synthetic_writers"], bias=False
        ).to(device)
        optimizer.add_param_group({"params": head.parameters()})
    step = 0
    previous_time = 0.0
    if resume is not None:
        step = resume["step"]
        previous_time = resume["train_time_s"]
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        if ema is not None:
            for name, value in ema.shadow.items():
                value.copy_(resume["ema_state_dict"][name])
        if head is not None and resume["phase_synthetic"]:
            head.load_state_dict(resume["synthetic_head"])

    def save_periodic(step, optimizer):
        weights = _weights(model, cfg, step, ema, classifier if synthetic else None)
        _atomic_save(weights, checkpoint / f"model_step_{step:06d}.pt")
        now = timestamp(device)
        state = dict(
            **weights,
            optimizer_state_dict=optimizer.state_dict(),
            step=step,
            phase_synthetic=synthetic,
            phase_step=i,
            phase_time_s=now - start,
            train_time_s=now - started,
            rng_state=_rng_state(source),
        )
        state.setdefault("ema_state_dict", None)
        if synthetic and head is not None:
            state.update(synthetic_head=head.state_dict(), writer_indices=model.writer_indices)
        _atomic_save(state, checkpoint / "latest_resume.pt")

    if on_save is None and checkpoint is not None:
        on_save = save_periodic
    save_every = cfg.get("save_every", 0)
    started = timestamp(device) - previous_time
    with ThreadPoolExecutor(max_workers=1) as pool:
        for synthetic in (True, False):
            if synthetic and (not pre_steps or (resume and not resume["phase_synthetic"])):
                continue
            i = resume["phase_step"] if resume else 0
            minutes = pre_minutes if synthetic else (total_minutes or 0) - pre_minutes
            steps = pre_steps if synthetic else (limit - step + i if limit else None)
            phase = (
                "synthetic" if synthetic else ("mixed" if cfg.get("extra_cache_dirs") else "brush")
            )
            if head is not None:
                # Synthetic IDs have no correspondence to the real training writers.
                model.writer_indices = {} if synthetic else train_indices
                model.style_encoder.classifier = head if synthetic else classifier
            source = pretrain_pairs if synthetic and pretrain_pairs is not None else pairs
            start = timestamp(device) - (resume["phase_time_s"] if resume else 0)
            if resume is not None:
                _restore_rng(resume["rng_state"], source)
                if synthetic and head is not None:
                    model.writer_indices = resume["writer_indices"]
                resume = None
            while steps is None or i < steps:
                elapsed = perf_counter() - start
                if i and minutes and elapsed >= 60 * minutes:
                    break
                progress = max(
                    i / steps if steps else 0, elapsed / (60 * minutes) if minutes else 0
                )
                if not synthetic and limit and cfg.get("finetune_only_primary_frac"):
                    progress = step / limit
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
                if (
                    on_save
                    and save_every > 0
                    and step % save_every == 0
                    and (limit is None or step < limit)
                ):
                    on_save(step, optimizer)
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
                target_modules=cfg.get("tta_target_modules"),
                anchor_weight=cfg.get("tta_anchor_weight", 0.0),
                anchor_texts=cfg.get("tta_anchor_texts"),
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


def load_initial_weights(model, cfg, saved=None, *, allow_classifier_resize=False):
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
    if (allow_classifier_resize or cfg.get("allow_classifier_resize")) and not cfg.get("eval_only"):
        key = "style_encoder.classifier.weight"
        head = model.style_encoder.classifier
        if (
            head is not None
            and key in state
            and state[key].shape[1:] == head.weight.shape[1:]
            and state[key].size(0) != head.out_features
        ):
            state = state | {key: head.weight.detach()}
    model.load_state_dict(state, strict=True)


def main():
    cfg = parse_args()
    exp_id = cfg["exp_id"]
    configure_device(cfg["device"])
    root = Path(cfg["output_root"])
    output = root / "outputs" / exp_id
    checkpoint = root / "checkpoints" / exp_id
    ledger = root / "experiments/ledger.jsonl"
    resume_path = cfg["resume_checkpoint"]
    if resume_path == "auto":
        latest = checkpoint / "latest_resume.pt"
        resume_path = latest if latest.is_file() else None
    resuming = bool(cfg["resume_checkpoint"])
    if (not resuming and (output.exists() or (not cfg["eval_only"] and checkpoint.exists()))) or (
        ledger.exists()
        and any(json.loads(line)["exp_id"] == exp_id for line in ledger.read_text().splitlines())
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
    writer_ids = splits["train"]
    if cfg["eval_only"]:
        writer_ids = saved.get("config", {}).get("train_writer_ids", writer_ids)
    else:
        if dataset is not None:
            corpora = _CachedCorpora(dataset, splits, cfg)
            writer_ids = corpora.writer_ids
        if cfg.get("extra_cache_dirs") or cfg.get("auto_num_train_writers"):
            cfg["train_writer_ids"] = writer_ids
        if cfg.get("auto_num_train_writers"):
            options["num_train_writers"] = cfg["model_args"]["num_train_writers"] = len(writer_ids)
    model = generator(vocab, **options).to(cfg["device"])
    model.writer_indices = {writer: i for i, writer in enumerate(writer_ids)}
    resume = None
    if resume_path:
        resume = torch.load(resume_path, map_location="cpu", weights_only=True)
        load_initial_weights(model, cfg | {"allow_classifier_resize": False}, resume)
        if "optimizer_state_dict" not in resume:
            raise ValueError("resume requires a training checkpoint with optimizer state")
    elif cfg.get("init_checkpoint"):
        load_initial_weights(model, cfg, saved)
        del saved
    print(
        f"{generator.__name__} parameters = {sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )
    score_arm = partial(score, model, cache=dataset)
    output.mkdir(parents=True, exist_ok=resuming)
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
            pairs = CachedPairs(corpora, splits, cfg, model.max_target_len)
            if cfg["pretrain_synthetic_steps"] and cfg.get("max_steps", 2) > 1:
                pretrain_pairs = synthetic_pairs(train_data, dataset, cfg, model.max_target_len)
        checkpoint.mkdir(parents=True, exist_ok=resuming)
        ema = EMA(model, cfg["ema_decay"]) if cfg["ema_decay"] else None
        steps, train_time = train(
            model,
            pairs,
            cfg,
            audit=audit,
            pretrain_pairs=pretrain_pairs,
            ema=ema,
            resume=resume,
            checkpoint=checkpoint,
        )
        weights = _weights(model, cfg, steps, ema)
        _atomic_save(weights, checkpoint / "model.pt")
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
