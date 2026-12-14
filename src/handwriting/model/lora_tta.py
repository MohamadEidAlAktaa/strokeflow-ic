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


@contextmanager
def adapt_writer_lora(
    model, ref_samples, steps=100, lr=1e-3, prior_weight=1e-2, *, rank=4, amp_bf16=True
):
    """Fit temporary attention updates with a zero-centered prior per writer."""
    if not ref_samples or steps < 0 or rank < 1 or lr <= 0 or prior_weight < 0:
        raise ValueError("invalid writer adaptation settings")
    effective_prior = prior_weight / len(ref_samples)
    requires_grad = {p: p.requires_grad for p in model.parameters()}
    modes = {m: m.training for m in model.modules()}
    originals, params = [], []
    try:
        model.eval().requires_grad_(False)
        for block in model.blocks:
            for name in ("qkv", "proj"):
                base = getattr(block.attn, name)
                adapter = LoRALinear(base, rank)
                originals.append((block.attn, name, base))
                setattr(block.attn, name, adapter)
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
