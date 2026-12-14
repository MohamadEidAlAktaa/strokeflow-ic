"""Width-free writer style from masked reference trajectories."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def supcon_loss(emb1, emb2, writer_ids, temp=0.1):
    """Symmetric cross-view InfoNCE, averaging over all same-writer positives."""
    if temp <= 0:
        raise ValueError("temperature must be positive")
    with torch.autocast(emb1.device.type, enabled=False):
        scores = F.normalize(emb1.float()) @ F.normalize(emb2.float()).T / temp
        same = writer_ids[:, None] == writer_ids[None, :]
        weights = same.float() / same.sum(1, keepdim=True)
        log_probs = scores.log_softmax(1) + scores.T.log_softmax(1)
        return -0.5 * (weights * log_probs).sum(1).mean()


class FactorizedStyleEncoder(nn.Module):
    """Return global style, geometric moment predictions and local features.

    Masks are True on real tokens. An empty prompt has zero global style.
    The generator uses the full style vector. Metric heads use its unit direction.
    """

    def __init__(
        self,
        in_dim=3,
        d=256,
        style_dim=32,
        *,
        bn_neck=False,
        num_train_writers=0,
        scale=24.0,
        margin=0.25,
        margin_warmup_steps=500,
    ):
        super().__init__()
        if (
            num_train_writers < 0
            or scale <= 0
            or not 0 <= margin < math.pi / 2
            or margin_warmup_steps < 0
        ):
            raise ValueError("invalid ArcFace settings")
        self.input = nn.Linear(in_dim, d)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Conv1d(d, d, 9, padding=4), nn.GELU(), nn.Conv1d(d, d, 1))
            for _ in range(4)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in self.layers)
        self.pool = nn.Linear(d, 1)
        self.bn_neck = bn_neck
        if bn_neck:
            self.pool_norm = nn.BatchNorm1d(2 * d)
            self.emb_norm = nn.BatchNorm1d(style_dim, affine=False)
        self.style = nn.Linear(2 * d if bn_neck else d, style_dim)
        self.moments = nn.Linear(style_dim, 4)
        self.classifier = (
            nn.Linear(style_dim, num_train_writers, bias=False) if num_train_writers else None
        )
        self.scale, self.margin, self.margin_warmup_steps = scale, margin, margin_warmup_steps

    def arcface_logits(self, style, writer_ids=None, step=0):
        """Use cos(theta + m) for labeled classes, plain cosine for accuracy."""
        if self.classifier is None:
            raise ValueError("ArcFace requires num_train_writers > 0")
        with torch.autocast(style.device.type, enabled=False):
            cosine = F.linear(F.normalize(style.float()), F.normalize(self.classifier.weight))
            warmup = self.margin_warmup_steps
            margin = self.margin * (min(1, step / warmup) if warmup else 1)
            if writer_ids is not None and margin:
                index = writer_ids[:, None]
                target = cosine.gather(1, index).clamp(-1 + 1e-6, 1 - 1e-6)
                sine = (1 - target.square()).sqrt()
                shifted = target * math.cos(margin) - sine * math.sin(margin)
                # Keep the penalty monotone when theta + margin crosses pi.
                shifted = torch.where(
                    target > -math.cos(margin), shifted, target - margin * math.sin(margin)
                )
                cosine = cosine.scatter(1, index, shifted)
            return self.scale * cosine

    def forward(self, tokens, mask):
        valid = mask.unsqueeze(-1)
        x = self.input(tokens).float().masked_fill(~valid, 0)
        for layer, norm in zip(self.layers, self.norms):
            residual = layer(x.transpose(1, 2)).transpose(1, 2)
            x = norm(x + residual.float()).masked_fill(~valid, 0)
        scores = self.pool(x).float().masked_fill(~valid, -1e30)
        weights = scores.softmax(1)
        pooled = (weights * x).sum(1)
        use_bn = self.bn_neck and (not self.training or len(tokens) > 1)
        if self.bn_neck:
            variance = (weights * (x - pooled[:, None]).square()).sum(1)
            pooled = torch.cat((pooled, (variance + 1e-6).sqrt()), -1)
        style = self.style(self.pool_norm(pooled) if use_bn else pooled).float()
        if use_bn:
            style = self.emb_norm(style)
        style = style * mask.any(1, keepdim=True)
        emb = F.normalize(style, dim=-1) if self.bn_neck or self.classifier is not None else style
        return style, self.moments(emb).float(), x
