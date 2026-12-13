"""Train one Fable arm, score the frozen K-shot prompts and record its artifacts."""

import argparse
import json
import random
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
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
from handwriting.data.glyphs import GLYPHS
from handwriting.data.synthetic import SyntheticWriterGenerator
from handwriting.eval.online_htr import CharVocab, OnlineCTCHTR
from handwriting.eval.renderer import save_audit_grid
from handwriting.eval.suite import EvalCase, append_ledger_row, evaluate
from handwriting.eval.writer_id import OnlineWriterEncoder
from handwriting.ingest.appearance import AppearanceProfile
from handwriting.model import MDNBaseline, StrokeFlowIC, adapt_writer_lora
from handwriting.model.conditioning import align_reference

ROOT = Path(__file__).resolve().parents[1]


def read_config(path):
    """Variants inherit a sibling YAML file, overriding individual model options."""
    config = yaml.safe_load(path.read_text())
    if "extends" in config:
        base = read_config(path.parent / config.pop("extends"))
        config["model_args"] = base.get("model_args", {}) | config.get("model_args", {})
        config = base | config
    return config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"])
    parser.add_argument("--split", choices=["val", "test"])
    parser.add_argument("--exp-id")
    parser.add_argument("--data-dir")
    parser.add_argument("--eval-dir")
    for arg in ("max-steps", "eval-k", "max-eval-writers", "max-targets-per-writer"):
        parser.add_argument("--" + arg, type=int)
    parser.add_argument("--no-ledger", action="store_true", default=None)
    args = vars(parser.parse_args())
    config = read_config(args.pop("config"))
    if args["eval_k"] is not None and config.get("sweep_k"):
        config["sweep_k"] = [args["eval_k"]]
    cfg = dict(
        seed=42,
        device="mps" if torch.backends.mps.is_available() else "cpu",
        split="val",
        eval_k=5,
        train_k=5,
        lr=0.0003,
        log_every=10,
        data_dir="data/processed/brush",
        eval_dir="checkpoints/eval",
        no_ledger=False,
        character_dropout=True,
        pretrain_synthetic_steps=0,
        pretrain_synthetic_writers=5000,
    )
    cfg.update(config)
    cfg.update({k: v for k, v in args.items() if v is not None})
    name = cfg["exp_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name.lower() == "eval":
        parser.error("invalid or reserved experiment ID")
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
    ):
        if key in cfg and cfg[key] <= 0:
            parser.error(f"{key} must be positive")
    if cfg["pretrain_synthetic_steps"] < 0 or (
        cfg.get("pretrain_minutes")
        and not 0 < cfg["pretrain_minutes"] < cfg.get("budget_minutes", 0)
    ):
        parser.error("invalid pretraining budget")
    if "max_steps" not in cfg and "budget_minutes" not in cfg:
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
        self.words = sorted(
            {
                s.text
                for s in samples
                if s.text.strip() and all(c in GLYPHS or c.isspace() for c in s.text)
            }
        )
        if cfg["pretrain_synthetic_steps"] and not self.words:
            raise ValueError("no training words supported by the synthetic generator")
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
                    self.writers[i] = SyntheticWriterGenerator(self.cfg["seed"] + i)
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


def train(model, pairs, cfg):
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
    use_bf16 = cfg["device"] == "mps" and cfg.get("amp_bf16", True) and cfg["model"] == "strokeflow_ic"
    started = perf_counter()
    step = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        for synthetic in (True, False):
            if synthetic and not pre_steps:
                continue
            minutes = pre_minutes if synthetic else (total_minutes or 0) - pre_minutes
            steps = pre_steps if synthetic else (limit - step if limit else None)
            phase = "synthetic" if synthetic else "brush"
            start = perf_counter()
            i = 0
            while steps is None or i < steps:
                elapsed = perf_counter() - start
                if i and minutes and elapsed >= 60 * minutes:
                    break
                progress = max(
                    i / steps if steps else 0, elapsed / (60 * minutes) if minutes else 0
                )
                optimizer.zero_grad(set_to_none=True)
                logs = defaultdict(float)
                micro_groups = [
                    [pairs.draw(synthetic, progress) for _ in range(min(micro, size - off))]
                    for off in range(0, size, micro)
                ]
                next_fut = pool.submit(model.prepare_batch, micro_groups[0])
                for idx, group in enumerate(micro_groups):
                    batch = next_fut.result()
                    if idx + 1 < len(micro_groups):
                        next_fut = pool.submit(model.prepare_batch, micro_groups[idx + 1])
                    n = len(group)
                    ac = (
                        torch.autocast("mps", dtype=torch.bfloat16)
                        if use_bf16
                        else nullcontext()
                    )
                    with ac:
                        terms = model.loss(batch)
                    (terms["loss"] * (n / size)).backward()
                    for key, value in terms.items():
                        logs[key] += value.detach() * (n / size)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                i += 1
                if i == 1 or i % cfg["log_every"] == 0 or i == steps:
                    values = {k: float(v) for k, v in logs.items()}
                    print(
                        json.dumps(
                            dict(
                                phase=phase,
                                step=step,
                                iterations_per_sec=i / (perf_counter() - start),
                                **values,
                            ),
                            allow_nan=False,
                        ),
                        flush=True,
                    )
    if cfg["device"] == "mps":
        torch.mps.synchronize()
    return step, perf_counter() - started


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


def score(model, groups, evaluators, cfg, adapt, train_time, grid):
    htr, writer = evaluators
    cases, gallery, rows, indices = [], [], [], []
    infer_time = adapt_time = 0
    model.eval()
    for i, (refs, targets) in enumerate(groups):
        gallery.extend(refs)
        prompt = [align_reference(s, htr) for s in refs]
        seed = cfg["seed"] + i
        torch.manual_seed(seed)
        context = (
            adapt_writer_lora(model, prompt, steps=cfg.get("tta_steps", 50))
            if adapt
            else nullcontext()
        )
        start = perf_counter()
        with context:
            if adapt:
                if cfg["device"] == "mps":
                    torch.mps.synchronize()
                adapt_time += perf_counter() - start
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
            start = perf_counter()
            generated = model.sample_many(
                prompt, [s.text for s in targets], **cfg.get("sampling", {})
            )
            cases.extend(EvalCase(g, t) for g, t in zip(generated, targets, strict=True))
            infer_time += perf_counter() - start
    result = evaluate(
        cases, gallery, htr, writer, batch_size=cfg.get("eval_batch_size", 8), audit_indices=indices
    )
    if grid:
        metrics, details = result
        for row, index, detail in zip(rows, indices, details, strict=True):
            row.update(generated=cases[index].generated, held_out=cases[index].held_out, **detail)
        save_audit_grid(rows, grid)
    else:
        metrics = result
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


def plot_curve(curve, output):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 4), layout="constrained")
    for ax, key, title in zip(
        fig.subplots(1, 2),
        ("cer_unseen", "writer_cos_sim"),
        ("Unseen CER", "Writer cosine similarity"),
    ):
        for arm, label in (("icl", "ICL"), ("lora", "LoRA-4")):
            ax.plot([r["k"] for r in curve], [r[arm][key] for r in curve], marker="o", label=label)
        ax.set(xlabel="Reference words (K)", ylabel=title, xticks=[r["k"] for r in curve])
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(output / "adaptation_curve.png", dpi=160)


def main():
    cfg = parse_args()
    exp_id = cfg["exp_id"]
    output = Path("outputs") / exp_id
    checkpoint = Path("checkpoints") / exp_id
    ledger = Path("experiments/ledger.jsonl")
    if (
        output.exists()
        or checkpoint.exists()
        or (
            ledger.exists()
            and any(
                json.loads(line)["exp_id"] == exp_id for line in ledger.read_text().splitlines()
            )
        )
    ):
        raise ValueError("experiment already exists, choose a new --exp-id")
    splits, lookup, manifests = load_frozen_dataset(cfg["data_dir"])
    evaluators = load_evaluators(cfg, splits)
    split = cfg["split"]
    ks = cfg.get("sweep_k", [cfg["eval_k"]])
    groups = {k: evaluation_groups(manifests[split], splits[split], lookup, k, cfg) for k in ks}
    train_data = [s for s in lookup.values() if s.writer_id in splits["train"]]
    torch.manual_seed(cfg["seed"])
    vocab = CharVocab(train_data)
    generator = {"strokeflow_ic": StrokeFlowIC, "mdn_baseline": MDNBaseline}[cfg["model"]]
    model = generator(vocab, **cfg.get("model_args", {})).to(cfg["device"])
    print(
        f"{generator.__name__} parameters = {sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )
    pairs = TrainingPairs(train_data, cfg)
    output.mkdir(parents=True)
    checkpoint.mkdir(parents=True)
    snapshot = output / "config.yaml"
    snapshot.write_text(yaml.safe_dump(cfg, sort_keys=True))
    steps, train_time = train(model, pairs, cfg)
    torch.save(
        dict(
            state_dict=model.state_dict(),
            tokens=vocab.tokens,
            config=cfg,
            steps=steps,
            split_hash=splits["split_hash"],
        ),
        checkpoint / "model.pt",
    )
    grid = output / "audit_grid.png"
    if cfg.get("sweep_k"):
        curve = []
        primary = cfg["eval_k"] if cfg["eval_k"] in ks else ks[0]
        for k in ks:
            icl = score(model, groups[k], evaluators, cfg, False, train_time, None)
            lora = score(
                model, groups[k], evaluators, cfg, True, train_time, grid if k == primary else None
            )
            curve.append(dict(k=k, icl=icl, lora=lora))
            write_json(output / "adaptation_curve.json", curve)
        plot_curve(curve, output)
        metrics = curve[ks.index(primary)]["lora"].copy()
        for row in curve:
            for arm in ("icl", "lora"):
                metrics.update({f"k{row['k']}_{arm}_{key}": v for key, v in row[arm].items()})
    else:
        metrics = score(model, groups[ks[0]], evaluators, cfg, False, train_time, grid)
    write_json(output / "metrics.json", metrics)
    if not cfg["no_ledger"]:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        append_ledger_row(exp_id, commit, snapshot, splits["split_hash"], metrics, grid, ledger)
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
