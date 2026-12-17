"""Temporary writer adapters. The base modules are never updated or merged."""

import math
from contextlib import contextmanager
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from ..runtime import autocast


class LoRALinear(nn.Module):
    def __init__(self, base, rank=4):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B)


def _span(batch):
    """Hold out a contiguous suffix after tokenization, never cutting a cubic."""
    n = batch.target.size(1)
    cut = int(torch.randint(max(1, n // 5), max(2, 4 * n // 5 + 1), ())) if n > 1 else 0
    prefix = max(cut, 1)
    return replace(
        batch,
        full_ref=None,
        full_ref_mask=None,
        prefix_indices=None,
        ref=batch.ref[:, :prefix],
        ref_mask=batch.ref_mask[:, :prefix] & (cut > 0),
        ref_ids=batch.ref_ids[:, :prefix],
        ref_phase=batch.ref_phase[:, :prefix],
        target=batch.target[:, cut:],
        mask=batch.mask[:, cut:],
        target_start=cut,
    )


_ANCHOR_TEXTS = (
    "the quick",
    "brown fox",
    "hello world",
    "jumps over",
    "handwriting",
    "sample text",
)


def _adapter_sites(model, targets):
    names = ("qkv", "proj") if targets is None else tuple(targets)
    if (
        not names
        or len(set(names)) != len(names)
        or set(names) - {"qkv", "proj", "ref_kv", "style_proj"}
    ):
        raise ValueError("invalid LoRA target_modules")
    if "ref_kv" in names and not model.static_reference:
        raise ValueError("ref_kv requires static_reference")
    for block in model.blocks:
        for name in names:
            if name in ("qkv", "proj"):
                yield block.attn, name
    if "ref_kv" in names:
        yield model.ref_kv, "1"
    if "style_proj" in names:
        yield model, "style_proj"


@torch.no_grad()
def _velocity_anchors(model, refs, texts):
    """Freeze prompt features and interpolate fixed noise toward a zero flow target."""
    texts = _ANCHOR_TEXTS if texts is None else texts
    if not texts or not all(texts):
        raise ValueError("expected nonempty anchor texts")
    # Keep adapter initialization and training noise paired with the unanchored run.
    rng = torch.Generator(device=model.device).manual_seed(torch.initial_seed())
    prompt = model.prompt([refs], [texts[0]])
    reference = model.encode_prompt(prompt)
    anchors = []
    for text in texts:
        n = min(model.max_target_len, max(16, 8 * len(text)))
        ids = torch.tensor([model.vocab.encode(text)], device=model.device)
        batch = replace(
            prompt,
            text=ids,
            target=prompt.ref.new_zeros(1, n, model.in_dim),
            durations=torch.ones_like(ids, dtype=torch.float32),
            full_lengths=ids.new_full((1, 1), n),
        )
        ctx, _, _ = model.condition(batch, reference=reference)
        x0 = torch.randn((1, n, model.flow_dim), device=model.device, generator=rng)
        t = torch.empty(1, 1, 1, device=model.device).uniform_(0.1, 0.9, generator=rng)
        mask = torch.ones(1, n, dtype=torch.bool, device=model.device)
        inputs = ((1 - t) * x0, t, ctx, mask)
        anchors.append((inputs, model(*inputs)[0].detach()))
    return anchors


@contextmanager
def adapt_writer_lora(
    model,
    ref_samples,
    steps=100,
    lr=1e-3,
    prior_weight=1e-2,
    *,
    rank=4,
    amp_bf16=True,
    target_modules=None,
    anchor_weight=0.0,
    anchor_texts=None,
):
    """Fit temporary writer updates with an optional frozen velocity prior."""
    if (
        not ref_samples
        or steps < 0
        or rank < 1
        or lr <= 0
        or prior_weight < 0
        or not math.isfinite(anchor_weight)
        or anchor_weight < 0
    ):
        raise ValueError("invalid writer adaptation settings")
    sites = list(_adapter_sites(model, target_modules))
    effective_prior = prior_weight / len(ref_samples)
    requires_grad = {p: p.requires_grad for p in model.parameters()}
    modes = {m: m.training for m in model.modules()}
    originals, params = [], []
    try:
        model.eval().requires_grad_(False)
        anchors = []
        if anchor_weight and steps:
            with autocast(model.device.type, amp_bf16):
                anchors = _velocity_anchors(model, ref_samples, anchor_texts)
        for module, name in sites:
            base = getattr(module, name)
            adapter = LoRALinear(base, rank)
            originals.append((module, name, base))
            setattr(module, name, adapter)
            params.extend([adapter.A, adapter.B])
        optimizer = torch.optim.Adam(params, lr=lr)
        # Reuse one batch per held-out word. The one-shot mask changes each step.
        batches = {}
        with torch.enable_grad():
            for step in range(steps):
                i = step % len(ref_samples)
                refs = [s for j, s in enumerate(ref_samples) if i != j]
                if i not in batches:
                    batches[i] = model.prepare_batch([(refs or ref_samples, ref_samples[i])])
                batch = batches[i]
                if not refs:
                    batch = _span(batch)
                optimizer.zero_grad(set_to_none=True)
                with autocast(model.device.type, amp_bf16):
                    loss = model.loss(batch)["loss"]
                    if anchors:
                        inputs, frozen = anchors[step % len(anchors)]
                        loss = loss + anchor_weight * F.mse_loss(model(*inputs)[0], frozen)
                if effective_prior:
                    loss = loss + effective_prior * sum(p.square().sum() for p in params)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
        yield model
    finally:
        for module, name, base in originals:
            setattr(module, name, base)
        for p, flag in requires_grad.items():
            p.requires_grad_(flag)
        for m, mode in modes.items():
            m.training = mode
