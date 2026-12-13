"""Rectified flow over an unknown suffix of a clean writer prompt."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .conditioning import ConditionedGenerator


def _rotate(x, cos, sin):
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        if d % (2 * heads):
            raise ValueError("RoPE requires even head width")
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, valid, rope):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        out = F.scaled_dot_product_attention(
            _rotate(q, *rope), _rotate(k, *rope), v, attn_mask=valid[:, None, None, :]
        )
        return self.proj(out.transpose(1, 2).reshape(b, n, d)).float()


class Block(nn.Module):
    """Shared AdaLN-Zero projection with per-block modulation offsets."""

    def __init__(self, d, heads):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(6, d))
        self.attn = Attention(d, heads)
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        hidden = round(8 * d / 3)
        self.up = nn.Linear(d, 2 * hidden)
        self.down = nn.Linear(hidden, d)

    def forward(self, x, condition, valid, rope):
        a, b, g, c, d, h = (condition + self.offset).unbind(1)
        x = x + g[:, None] * self.attn(self.norm1(x) * (1 + b[:, None]) + a[:, None], valid, rope)
        u, v = self.up(self.norm2(x) * (1 + d[:, None]) + c[:, None]).chunk(2, -1)
        return x + h[:, None] * self.down(F.silu(u) * v).float()


@dataclass
class Context:
    prefix: torch.Tensor
    valid: torch.Tensor
    track: torch.Tensor
    style: torch.Tensor

    def drop(self, dropped):
        return Context(
            self.prefix.masked_fill(dropped[:, None, None], 0),
            self.valid & ~dropped[:, None],
            self.track.masked_fill(dropped[:, None, None], 0),
            self.style.masked_fill(dropped[:, None], 0),
        )


def _motion_stats(x, pen, mask):
    """Differentiable slant, aspect, lift rate and trajectory slope proxies."""
    xy = (x[..., :2] * mask[..., None]).cumsum(1)
    span = xy.masked_fill(~mask[..., None], -torch.inf).amax(1) - xy.masked_fill(
        ~mask[..., None], torch.inf
    ).amin(1)
    count = mask.sum(1)
    mean = (xy * mask[..., None]).sum(1) / count[:, None]
    dx, dy = ((xy - mean[:, None]) * mask[..., None]).unbind(-1)
    slope = (dx * dy).sum(1) / dx.square().sum(1).clamp_min(0.01)
    vx, vy = x[..., :2].unbind(-1)
    slant = torch.atan2((vx * vy.sign() * mask).sum(1), (vy.abs() * mask).sum(1) + 1e-4)
    return torch.stack(
        (slant, span[:, 0] / span[:, 1].clamp_min(0.1), (pen * mask).sum(1) / count, slope), -1
    )


class StrokeFlowIC(ConditionedGenerator):
    def __init__(
        self,
        vocab=None,
        representation="r1",
        *,
        d=384,
        depth=8,
        heads=6,
        style_width=256,
        text_dim=64,
        max_seq_len=1024,
        max_ref_len=512,
        alignment="soft_gaussian",
        pen_mode="dequantize",
        lambda_p=5.0,
        ref_text_drop_prob=0.30,
        cond_drop_prob=0.10,
        pos_loss_weight=0.1,
        moment_loss_weight=0.0,
        var_reg_weight=0.0,
        boundary_jitter=0.15,
    ):
        super().__init__(vocab, representation, style_width, text_dim, max_seq_len, alignment)
        if pen_mode not in ("dequantize", "factorized") or max_ref_len < 1:
            raise ValueError("invalid pen mode or reference length")
        self.pen_mode, self.lambda_p = pen_mode, lambda_p
        self.max_ref_len = max_ref_len
        self.ref_text_drop_prob, self.cond_drop_prob = ref_text_drop_prob, cond_drop_prob
        self.pos_loss_weight, self.moment_loss_weight = pos_loss_weight, moment_loss_weight
        self.var_reg_weight, self.boundary_jitter = var_reg_weight, boundary_jitter
        self.flow_dim = self.in_dim - int(pen_mode == "factorized")
        self.input = nn.Linear(self.in_dim + 1 + text_dim + (1 if alignment == "none" else 2), d)
        self.local = nn.Linear(style_width, d, bias=False)
        self.time_embed = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.style_proj = nn.Linear(32, d)
        self.modulate = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.modulate.weight)
        nn.init.zeros_(self.modulate.bias)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d)
        self.velocity = nn.Linear(d, self.flow_dim)
        self.pen = nn.Linear(d, 1) if pen_mode == "factorized" else None
        self.register_buffer("time_freq", 1000 * 10000 ** (-torch.arange(0, d, 2).float() / d))
        self.register_buffer(
            "rope_freq", 10000 ** (-torch.arange(0, d // heads, 2).float() / (d // heads))
        )

    def condition(self, batch, *, dropout=False, reference=None):
        style, moments, features = reference or self.style_encoder(batch.ref, batch.ref_mask)
        track, dur_loss = self.target_track(batch, style, self.boundary_jitter if dropout else 0)
        # Pool style across all K words, even when only a prefix fits the DiT.
        n = min(batch.ref.size(1), self.max_ref_len, self.max_seq_len - track.size(1))
        valid = batch.ref_mask[:, :n]
        ids = batch.ref_ids[:, :n]
        text = self.embedding(ids)
        phase = batch.ref_phase[:, :n]
        if self.alignment == "none":
            text = (
                text.sum(1, keepdim=True) / (ids != 0).sum(1)[:, None, None].clamp_min(1)
            ).expand_as(text)
            phase = phase[..., :1]
        ref_track = torch.cat((text, phase), -1).masked_fill((ids == 0)[..., None], 0)
        if dropout:
            ref_track = ref_track.masked_fill(
                torch.rand(len(style), 1, 1, device=self.device) < self.ref_text_drop_prob, 0
            )
        ref = batch.ref[:, :n]
        prefix = self.input(torch.cat((ref, torch.zeros_like(ref[..., :1]), ref_track), -1))
        ctx = Context(prefix + self.local(features[:, :n]), valid, track, style)
        if dropout:
            ctx = ctx.drop(torch.rand(len(style), device=self.device) < self.cond_drop_prob)
        return ctx, dur_loss, moments

    def forward(self, x_t, t, ctx, mask):
        """Predict velocity and optional clean pen logits on target tokens only."""
        x = F.pad(x_t, (0, self.in_dim - self.flow_dim))
        target = self.input(torch.cat((x, torch.ones_like(x[..., :1]), ctx.track), -1))
        x = torch.cat((ctx.prefix, target), 1).float()
        valid = torch.cat((ctx.valid, mask), 1)
        angles = valid.float().cumsum(1)[:, None, :, None] * self.rope_freq
        rope = angles.cos(), angles.sin()
        times = t.reshape(-1, 1) * self.time_freq
        c = self.time_embed(torch.cat((times.cos(), times.sin()), -1)) + self.style_proj(ctx.style)
        modulation = self.modulate(F.silu(c.float())).float().reshape(len(x), 6, -1)
        for block in self.blocks:
            x = block(x, modulation, valid, rope)
        hidden = self.norm(x[:, -mask.size(1) :])
        logits = None if self.pen is None else self.pen(hidden).squeeze(-1).float()
        return self.velocity(hidden).float(), logits

    def loss(self, batch):
        ctx, duration, moments = self.condition(batch, dropout=self.training)
        mask = batch.mask
        clean = batch.target
        pen = clean[..., -1]
        x1 = clean[..., : self.flow_dim]
        if self.pen is None:
            x1 = x1.clone()
            x1[..., -1] = 2 * pen - 1 + torch.empty_like(pen).uniform_(-0.3, 0.3)
        t = torch.rand(len(x1), 1, 1, device=self.device)

        def estimate():
            noise = torch.randn_like(x1)
            xt = (1 - t) * noise + t * x1
            velocity, logits = self(xt, t, ctx, mask)
            return velocity - (x1 - noise), xt + (1 - t) * velocity, logits

        def mean(values):
            return (values * mask).sum() / mask.sum()

        error, predicted, logits = estimate()
        geom = mean(error[..., : self.in_dim - 1].square().mean(-1))
        pen_loss = mean(
            error[..., -1].square()
            if logits is None
            else F.binary_cross_entropy_with_logits(logits, pen, reduction="none")
        )
        drift = (predicted[..., :2] - clean[..., :2]).cumsum(1)
        position = mean(
            t.squeeze(-1)
            * F.smooth_l1_loss(drift, torch.zeros_like(drift), reduction="none").mean(-1)
        )
        loss = geom + self.lambda_p * pen_loss + self.pos_loss_weight * position + duration
        terms = dict(flow=geom, pen=pen_loss, position=position, duration=duration)
        if self.moment_loss_weight:
            terms["moment"] = F.smooth_l1_loss(moments, batch.moments)
            loss = loss + self.moment_loss_weight * terms["moment"]
        if self.var_reg_weight:

            def stats(x, p):
                return _motion_stats(x, (x[..., -1] if p is None else p).sigmoid(), mask)

            _, second, pen2 = estimate()
            variance = (stats(predicted, logits) - stats(second, pen2)).square() / 4
            scale = variance.new_tensor([math.pi / 180, 1, 1, 1])
            terms["variance"] = F.l1_loss(variance, batch.real_variance * scale.square())
            loss = loss + self.var_reg_weight * terms["variance"]
        return dict(loss=loss, **terms)

    def _sample_tokens(self, batch, reference, *, nfe=12, solver="midpoint", cfg_scale=1.5):
        """Integrate with exactly nfe guided evaluations (Euler for an odd last step)."""
        if nfe < 1 or solver not in ("euler", "midpoint"):
            raise ValueError("invalid ODE solver or evaluation budget")
        ctx, _, _ = self.condition(batch, reference=reference)
        mask = torch.ones(ctx.track.shape[:2], device=self.device, dtype=torch.bool)
        x = torch.randn(1, mask.size(1), self.flow_dim, device=self.device)
        if cfg_scale != 1:
            null = ctx.drop(mask[:, 0])
            ctx = Context(*(torch.cat([getattr(null, k), getattr(ctx, k)]) for k in vars(ctx)))
            mask = mask.expand(2, -1)

        def field(state, time):
            t = state.new_full((len(mask),), time)
            v, p = self(state.expand(len(mask), -1, -1), t, ctx, mask)

            def guide(y):
                if y is None or len(y) == 1:
                    return y
                return y[:1] + cfg_scale * (y[1:] - y[:1])

            return guide(v), guide(p)

        i = 0
        while i < nfe:
            v, p = field(x, i / nfe)
            steps = 2 if solver == "midpoint" and i + 1 < nfe else 1
            if steps == 2:
                v, p = field(x + v / nfe, (i + 1) / nfe)
            x = x + v * (steps / nfe)
            i += steps
        if p is not None:
            x = torch.cat([x, p[..., None]], -1)
        x[..., -1] = (x[..., -1] > 0).float()
        return x[0]
