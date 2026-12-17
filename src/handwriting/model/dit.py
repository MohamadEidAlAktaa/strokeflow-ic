"""Rectified flow over an unknown suffix of a clean writer prompt."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .conditioning import ConditionedGenerator
from .style_encoder import supcon_loss


def prefix_attention_mask(ref_mask, target_mask):
    """SDPA uses True for allowed keys. Only target queries see target keys."""
    valid = torch.cat((ref_mask, target_mask), 1)
    n = ref_mask.size(1)
    allowed = valid[:, None, None, :].expand(-1, 1, valid.size(1), -1).clone()
    allowed[:, :, :n, n:] = False
    return allowed


def _rotate(x, cos, sin):
    # Rotate in fp32, then match the value dtype for fused attention.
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

    def forward(self, x, valid, rope, reference_kv=None):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        q, k = _rotate(q, *rope), _rotate(k, *rope)
        if reference_kv is not None:
            ref_k, ref_v = reference_kv
            k, v = torch.cat((ref_k, k), 2), torch.cat((ref_v, v), 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=valid)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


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

    def forward(self, x, condition, valid, rope, reference_kv=None, prefix_len=0):
        x = x.float()
        a, b, g, c, d, h = (condition + self.offset).unbind(2)

        def modulate(values, scale, shift):
            # Broadcast each segment separately to keep modulation O(B*d).
            if not prefix_len:
                return torch.addcmul(shift, values, 1 + scale)
            return torch.cat(
                (
                    torch.addcmul(shift[:, :1], values[:, :prefix_len], 1 + scale[:, :1]),
                    torch.addcmul(shift[:, 1:], values[:, prefix_len:], 1 + scale[:, 1:]),
                ),
                1,
            )

        def residual(x, update, gate):
            if not prefix_len:
                return torch.addcmul(x, gate, update)
            return torch.cat(
                (
                    torch.addcmul(x[:, :prefix_len], gate[:, :1], update[:, :prefix_len]),
                    torch.addcmul(x[:, prefix_len:], gate[:, 1:], update[:, prefix_len:]),
                ),
                1,
            )

        attention = self.attn(modulate(self.norm1(x), b, a), valid, rope, reference_kv)
        x = residual(x, attention, g)
        u, v = self.up(modulate(self.norm2(x), d, c)).chunk(2, -1)
        return residual(x, self.down(F.silu(u) * v), h)


@dataclass
class Context:
    prefix: torch.Tensor
    valid: torch.Tensor
    track: torch.Tensor
    style: torch.Tensor

    def drop(self, text, style):
        return Context(
            self.prefix.masked_fill(style[:, None, None], 0),
            self.valid & ~style[:, None],
            self.track.masked_fill(text[:, None, None], 0),
            self.style.masked_fill(style[:, None], 0),
        )


def _motion_stats(xy, velocity, pen, mask, *, r2=False, normalized=False):
    """Differentiable slant, aspect, lift rate and trajectory slope proxies."""
    span = xy.masked_fill(~mask[..., None], -torch.inf).amax(1) - xy.masked_fill(
        ~mask[..., None], torch.inf
    ).amin(1)
    count = mask.sum(1)
    mean = (xy * mask[..., None]).sum(1) / count[:, None]
    dx, dy = ((xy - mean[:, None]) * mask[..., None]).unbind(-1)
    slope = (dx * dy).sum(1) / dx.square().sum(1).clamp_min(0.01)
    vx, vy = velocity.unbind(-1)
    if normalized:
        # Fold reversed strokes onto the same axis and exclude pen-up jumps.
        lift = pen[:, 1:] if r2 else pen[:, :-1]
        draw = (1 - lift) * mask[:, 1:] * mask[:, :-1]
        dx, dy = vx[:, 1:], vy[:, 1:]
        weights = dy.abs() * draw
        angle = torch.atan2(dx * dy.sign(), dy.abs() + 1e-5)
        slant = (angle * weights).sum(1) / weights.sum(1).clamp_min(1e-3)
        # Reference lift ratios use R1 spacing (0.05), independent of codec.
        ink = (velocity[:, 1:].norm(dim=-1) * draw).sum(1)
        lifts = (pen * mask).sum(1)
        ratio = lifts / (lifts + ink / 0.05).clamp_min(1)
        return torch.stack(
            (slant * (12 / math.pi), span[:, 0] / span[:, 1].clamp_min(0.1), ratio, slope), -1
        )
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
        style_dim=32,
        bn_neck=False,
        num_train_writers=0,
        scale=24.0,
        margin=0.25,
        margin_warmup_steps=500,
        writer_id_loss_weight=0.0,
        supcon_loss_weight=0.0,
        text_dim=64,
        text_encoder_layers: int = 0,
        word_boundary_embed: bool = False,
        max_seq_len=1024,
        max_ref_len=512,
        alignment="soft_gaussian",
        stats=None,
        step=0.10,
        pen_mode=None,
        lambda_p=None,
        noise_eps=0.0,
        aux_pen_bce=False,
        pen_threshold=None,
        timestep_sampling=None,
        smooth_loss_weight=0.5,
        static_reference=False,
        prefix_lm_mask=False,
        random_ref_window=True,
        text_drop_prob=0.10,
        style_drop_prob=0.10,
        both_drop_prob=0.0,
        ref_text_drop_prob=0.30,
        cond_drop_prob=None,
        pos_loss_weight=0.1,
        moment_loss_weight=0.0,
        var_reg_weight=0.0,
        boundary_jitter=0.15,
    ):
        super().__init__(
            vocab,
            representation,
            style_width,
            text_dim,
            max_seq_len,
            alignment,
            stats=stats,
            step=step,
            style_dim=style_dim,
            bn_neck=bn_neck,
            num_train_writers=num_train_writers,
            scale=scale,
            margin=margin,
            margin_warmup_steps=margin_warmup_steps,
            text_encoder_layers=text_encoder_layers,
            word_boundary_embed=word_boundary_embed,
        )
        if pen_mode is None:
            pen_mode = "factorized" if self.absolute else "dequantize"
        if lambda_p is None:
            lambda_p = 3.0 if pen_mode == "joint_fm" else (1.0 if self.absolute else 5.0)
        if timestep_sampling is None:
            timestep_sampling = "logit_normal" if self.absolute else "uniform"
        if timestep_sampling not in ("logit_normal", "uniform"):
            raise ValueError("unknown timestep distribution")
        if cond_drop_prob is not None:
            text_drop_prob = style_drop_prob = cond_drop_prob
        if not all(
            0 <= p <= 1
            for p in (text_drop_prob, style_drop_prob, both_drop_prob, ref_text_drop_prob)
        ):
            raise ValueError("invalid condition dropout")
        self.both_drop_prob = both_drop_prob
        self.text_drop_prob, self.style_drop_prob = text_drop_prob, style_drop_prob
        self.timestep_sampling = timestep_sampling
        self.smooth_loss_weight = smooth_loss_weight
        self.random_ref_window = random_ref_window
        self.static_reference = static_reference
        self.prefix_lm_mask = prefix_lm_mask and not static_reference
        if static_reference:
            self.ref_kv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d))
            self.heads = heads
        if pen_mode not in ("dequantize", "factorized", "joint_fm", "clean_bce") or max_ref_len < 1:
            raise ValueError("invalid pen mode or reference length")
        if pen_threshold is None:
            pen_threshold = 0.0 if pen_mode == "joint_fm" else 0.09
        if not 0 <= noise_eps < 1 or not math.isfinite(pen_threshold):
            raise ValueError("invalid pen noise or threshold")
        if pen_mode != "joint_fm" and not 0 < pen_threshold < 1:
            raise ValueError("invalid probability threshold")
        if writer_id_loss_weight and not num_train_writers:
            raise ValueError("writer supervision requires num_train_writers")
        self.writer_id_loss_weight = writer_id_loss_weight
        self.supcon_loss_weight = supcon_loss_weight
        self.noise_eps, self.pen_threshold = noise_eps, pen_threshold
        self.aux_pen_bce = aux_pen_bce and pen_mode == "joint_fm"
        self.pen_mode, self.lambda_p = pen_mode, lambda_p
        self.max_ref_len = max_ref_len
        self.ref_text_drop_prob = ref_text_drop_prob
        if self.absolute:
            if max_ref_len >= max_seq_len:
                raise ValueError("reserve at least one target token")
            self.max_target_len = max_seq_len - max_ref_len
            self.seg_embed = nn.Embedding(2, d)
        self.pos_loss_weight, self.moment_loss_weight = pos_loss_weight, moment_loss_weight
        self.var_reg_weight, self.boundary_jitter = var_reg_weight, boundary_jitter
        self.flow_dim = self.in_dim - int(pen_mode in ("factorized", "clean_bce"))
        self.input = nn.Linear(self.in_dim + 1 + text_dim + (1 if alignment == "none" else 2), d)
        self.local = nn.Linear(style_width, d, bias=False)
        self.time_embed = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.style_proj = nn.Linear(style_dim, d)
        self.modulate = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.modulate.weight)
        nn.init.zeros_(self.modulate.bias)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d)
        self.velocity = nn.Linear(d, self.flow_dim)
        self.pen = nn.Linear(d, 1) if self.flow_dim < self.in_dim or self.aux_pen_bce else None
        if pen_mode == "clean_bce" or self.aux_pen_bce:
            self.clean_pen = nn.Linear(self.flow_dim, d, bias=False)
        self.register_buffer("time_freq", 1000 * 10000 ** (-torch.arange(0, d, 2).float() / d))
        self.register_buffer(
            "rope_freq", 10000 ** (-torch.arange(0, d // heads, 2).float() / (d // heads))
        )

    def condition(self, batch, *, dropout=False, reference=None):
        style, moments, features = reference or self.encode_prompt(batch)
        track, dur_loss = self.target_track(batch, style, self.boundary_jitter if dropout else 0)
        # Legacy prompts can be longer than the attention budget.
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
            drop_text, drop_style = torch.rand(2, len(style), device=self.device)
            both = (
                torch.rand(len(style), device=self.device) < self.both_drop_prob
                if self.both_drop_prob
                else False
            )
            ctx = ctx.drop(
                (drop_text < self.text_drop_prob) | both, (drop_style < self.style_drop_prob) | both
            )
        return ctx, dur_loss, moments

    def forward(self, x_t, t, ctx, mask):
        """Predict velocity and optional clean pen logits on target tokens only."""
        x = F.pad(x_t, (0, self.in_dim - self.flow_dim))
        target = self.input(torch.cat((x, torch.ones_like(x[..., :1]), ctx.track), -1))
        valid = torch.cat((ctx.valid, mask), 1)
        prefix = ctx.prefix
        if self.absolute:
            prefix = prefix + self.seg_embed.weight[0].to(prefix.dtype)
            target = target + self.seg_embed.weight[1].to(target.dtype)
            positions = torch.cat(
                [torch.arange(span.size(1), device=self.device) for span in (prefix, target)]
            )[None]
        else:
            positions = valid.float().cumsum(1)
        angles = positions[:, None, :, None] * self.rope_freq
        rope = angles.cos(), angles.sin()
        reference_kv = None
        if self.static_reference:
            # Compute prompt keys and values once for all blocks. Each block still
            # attends to the entire prompt and the evolving noisy target.
            b, n, _ = prefix.shape
            kv = self.ref_kv(prefix.float()).reshape(b, n, 2, self.heads, -1)
            k, v = kv.permute(2, 0, 3, 1, 4).unbind()
            reference_kv = _rotate(k, *(a[:, :, :n] for a in rope)), v
            rope = tuple(a[:, :, n:] for a in rope)
            x = target
        else:
            x = torch.cat((prefix, target), 1)
        times = t.reshape(-1, 1)
        prefix_len = 0
        if self.prefix_lm_mask:
            prefix_len = prefix.size(1)
            valid = prefix_attention_mask(ctx.valid, mask)
            times = torch.cat((torch.ones_like(times), times), 1)
        else:
            valid = valid[:, None, None, :]
        angles = times[..., None] * self.time_freq
        # Casting low-precision projection outputs back to float loses precision.
        with torch.autocast(x.device.type, enabled=False):
            c = self.time_embed(torch.cat((angles.cos(), angles.sin()), -1))
            c = c + self.style_proj(ctx.style.float())[:, None]
            modulation = self.modulate(F.silu(c)).reshape(len(x), times.size(1), 6, -1)
        for block in self.blocks:
            x = block(x, modulation, valid, rope, reference_kv, prefix_len)
        with torch.autocast(x.device.type, enabled=False):
            hidden = self.norm(x[:, -mask.size(1) :].float())
            velocity = self.velocity(hidden)
            if self.pen_mode == "clean_bce" or self.aux_pen_bce:
                clean = x_t + (1 - t.reshape(-1, 1, 1)) * velocity
                hidden = hidden + self.clean_pen(clean)
            logits = None if self.pen is None else self.pen(hidden).squeeze(-1)
            return velocity, logits

    def _flow_terms(self, error, x1, t, mask, pen):
        # v_blind = -xt/(1-t), so its residual is exactly -x1/(1-t).
        # Use identical masks and channel weighting for both predictors.
        width = self.in_dim - 1
        valid = mask[..., None].expand(-1, -1, width)
        if self.representation == "r2_abs":
            draw = mask & (pen < 0.5)
            valid = torch.cat((valid[..., :2], draw[..., None].expand(-1, -1, 4)), -1)
        squared = error[..., :width].square().masked_fill(~valid, 0)
        blind = (x1[..., :width] / (1 - t).clamp_min(1e-5)).square().masked_fill(~valid, 0)
        count = valid.sum((0, 1)).float()
        total = squared.sum((0, 1))
        blind_total = blind.sum((0, 1))
        terms = dict(
            flow=total.sum() / count.sum().clamp_min(1),
            flow_pos=total[:2].sum() / count[:2].sum().clamp_min(1),
            flow_blind_ratio=total.detach().sum() / blind_total.sum().clamp_min(1e-8),
        )
        if self.absolute:
            labels = ("x", "y", "c1u", "c1v", "c2u", "c2v")[:width]
            per_channel = total.detach() / count.clamp_min(1)
            ratios = total.detach() / blind_total.clamp_min(1e-8)
            for name, mse, ratio in zip(labels, per_channel, ratios, strict=True):
                terms[f"flow_{name}"] = mse
                terms[f"flow_blind_ratio_{name}"] = ratio
        if width > 2:
            terms["flow_shape"] = total[2:].sum() / count[2:].sum().clamp_min(1)
        return terms

    def _smoothness(self, predicted, clean, t, mask, pen):
        connected = pen[:, 1:] if self.representation == "r2_abs" else pen[:, :-1]
        pairs = mask[:, 1:] & mask[:, :-1] & (connected < 0.5)
        # Both the mean and the deterministic ramp cancel in the position error.
        delta = (predicted[..., :2] - clean[..., :2]) * self.stats_std[:2]
        energy = (delta[:, 1:] - delta[:, :-1]).square().sum(-1)
        return (energy * pairs * t.squeeze(-1)).sum() / pairs.sum().clamp_min(1)

    def _flow_target(self, clean):
        pen = clean[..., -1]
        x1 = clean[..., : self.flow_dim].clone()
        if self.flow_dim == self.in_dim:
            eps = 0.3 if self.pen_mode == "dequantize" else self.noise_eps
            x1[..., -1] = 2 * pen - 1
            if eps:
                x1[..., -1] += torch.empty_like(pen).uniform_(-eps, eps)
        if self.representation == "r2_abs":
            x1[..., 2:6] = x1[..., 2:6].masked_fill((pen > 0.5)[..., None], 0)
        return x1

    def _predicted_moments(self, batch, x, logits, *, normalized=False):
        if self.pen_mode == "joint_fm":
            prob = ((x[..., -1] + 1) / 2).clamp(0, 1)
        else:
            prob = (x[..., -1] if logits is None else logits).sigmoid()
        if self.absolute:
            xy = x[..., :2] * self.stats_std[:2] + self.stats_mean[:2]
            progress = torch.arange(x.size(1), device=x.device) + batch.target_start
            width = (batch.text != 0).sum(1, keepdim=True) * self.w_bar
            xy[..., 0] += progress * width / (batch.full_lengths - 1).clamp_min(1)
            velocity = torch.diff(xy, dim=1, prepend=xy[:, :1])
        else:
            velocity = x[..., :2]
            xy = (velocity * batch.mask[..., None]).cumsum(1)
        return _motion_stats(
            xy,
            velocity,
            prob,
            batch.mask,
            r2=self.representation.startswith("r2"),
            normalized=normalized,
        )

    def loss(self, batch, *, step=0):
        reference = self.encode_prompt(batch)
        ctx, duration, moments = self.condition(batch, dropout=self.training, reference=reference)
        mask = batch.mask
        clean = batch.target
        pen = clean[..., -1]
        x1 = self._flow_target(clean)
        shape = (len(x1), 1, 1)
        t = (
            torch.randn(shape, device=self.device).sigmoid()
            if self.timestep_sampling == "logit_normal"
            else torch.rand(shape, device=self.device)
        )

        def estimate():
            noise = torch.randn_like(x1)
            xt = (1 - t) * noise + t * x1
            velocity, logits = self(xt, t, ctx, mask)
            return velocity - (x1 - noise), xt + (1 - t) * velocity, logits

        def mean(values):
            return (values * mask).sum() / mask.sum()

        error, predicted, logits = estimate()
        terms = self._flow_terms(error, x1, t, mask, pen)
        if logits is not None:
            bce = F.binary_cross_entropy_with_logits(logits, pen, reduction="none")
            if self.pen_mode != "factorized":
                bce = bce * t.squeeze(-1).square()
        pen_loss = mean(error[..., -1].square() if self.flow_dim == self.in_dim else bce)
        terms.update(pen=pen_loss, duration=duration)
        loss = terms["flow"] + self.lambda_p * pen_loss + duration
        if self.aux_pen_bce:
            terms["aux_pen_bce"] = mean(bce)
            loss = loss + terms["aux_pen_bce"]
        if self.absolute:
            terms["smooth"] = self._smoothness(predicted, clean, t, mask, pen)
            loss = loss + self.smooth_loss_weight * terms["smooth"]
        else:
            drift = (predicted[..., :2] - clean[..., :2]).cumsum(1)
            terms["position"] = mean(
                t.squeeze(-1)
                * F.smooth_l1_loss(drift, torch.zeros_like(drift), reduction="none").mean(-1)
            )
            loss = loss + self.pos_loss_weight * terms["position"]
        if self.training and batch.writer_ids is not None:
            style = reference[0]
            labels = batch.writer_ids
            if self.style_encoder.classifier is not None:
                scores = self.style_encoder.arcface_logits(style, labels, step)
                terms["writer_id"] = F.cross_entropy(scores, labels)
                with torch.no_grad():
                    top = self.style_encoder.arcface_logits(style).argmax(1)
                    terms["style_train_top1"] = (top == labels).float().mean()
                loss = loss + self.writer_id_loss_weight * terms["writer_id"]
            if self.supcon_loss_weight:
                # Pair sampling already holds out this same-writer word. Its
                # embedding participates only in the contrastive objective.
                other = self.style_encoder(clean, mask)[0]
                terms["supcon"] = supcon_loss(style, other, labels)
                loss = loss + self.supcon_loss_weight * terms["supcon"]
        if self.moment_loss_weight:
            target = batch.moments
            if self.pen_mode in ("joint_fm", "clean_bce") or self.style_encoder.bn_neck:
                target = target / target.new_tensor([15, 1, 1, 1])
                motion = self._predicted_moments(batch, predicted, logits, normalized=True)
                penalty = F.smooth_l1_loss(motion, target, reduction="none")
                terms["moment_x1"] = (t.squeeze(-1) * penalty).mean()
                loss = loss + self.moment_loss_weight * terms["moment_x1"]
            terms["moment"] = F.smooth_l1_loss(moments, target)
            loss = loss + self.moment_loss_weight * terms["moment"]
        if self.var_reg_weight:
            _, second, pen2 = estimate()
            first_stats = self._predicted_moments(batch, predicted, logits)
            variance = (first_stats - self._predicted_moments(batch, second, pen2)).square() / 4
            scale = variance.new_tensor([math.pi / 180, 1, 1, 1])
            terms["variance"] = F.l1_loss(variance, batch.real_variance * scale.square())
            loss = loss + self.var_reg_weight * terms["variance"]
        return dict(loss=loss, **terms)

    def _draws(self, batch, reference, texts, **options):
        if len(texts) == 1 or not self.absolute or self.pen_mode not in ("joint_fm", "clean_bce"):
            yield from super()._draws(batch, reference, texts, **options)
            return
        # Absolute models reserve a fixed prompt window. Batch the ODE across
        # a writer's queries while keeping the same noise draws as single calls.
        ctx, _, _ = self.condition(batch, reference=reference)
        tracks, starts = [ctx.track[0]], [batch.char_starts[0]]
        for i, text in enumerate(texts[1:], 1):
            self._set_query(batch, text, i)
            track, _ = self.target_track(batch, ctx.style)
            tracks.append(track[0])
            starts.append(batch.char_starts[0])
        b = len(tracks)
        ctx = Context(
            ctx.prefix.expand(b, -1, -1),
            ctx.valid.expand(b, -1),
            self._pad(tracks),
            ctx.style.expand(b, -1),
        )
        lengths = [len(track) for track in tracks]
        tokens = self._integrate(ctx, lengths, **options)
        for row, length, start in zip(tokens, lengths, starts, strict=True):
            yield row[:length], start

    def _sample_tokens(self, batch, reference, **options):
        ctx, _, _ = self.condition(batch, reference=reference)
        return self._integrate(ctx, [ctx.track.size(1)], **options)[0]

    def _integrate(
        self,
        ctx,
        lengths,
        *,
        nfe=12,
        solver="midpoint",
        cfg_scale=None,
        cfg_text=None,
        cfg_style=None,
        style_cfg_interval: tuple[float, float] | None = None,
        pen_threshold=None,
    ):
        """Use nfe ODE evaluations, plus one clean classifier call for clean_bce."""
        if nfe < 1 or solver not in ("euler", "midpoint", "heun"):
            raise ValueError("invalid ODE solver or evaluation budget")
        if style_cfg_interval is not None:
            lo, hi = style_cfg_interval
            if not 0 <= lo <= hi <= 1:
                raise ValueError("style CFG interval must lie in [0, 1]")
        threshold = self.pen_threshold if pen_threshold is None else pen_threshold
        if not math.isfinite(threshold) or (self.pen_mode == "clean_bce" and not 0 < threshold < 1):
            raise ValueError("invalid pen threshold")
        positions = torch.arange(ctx.track.size(1), device=self.device)
        mask = positions[None] < torch.tensor(lengths, device=self.device)[:, None]
        x = self._pad([torch.randn(n, self.flow_dim, device=self.device) for n in lengths])
        if cfg_scale is None:
            cfg_scale = 1.0 if self.absolute else 1.5
        text = cfg_scale if cfg_text is None else cfg_text
        style = cfg_scale if cfg_style is None else cfg_style

        def prepare(scale):
            if text == scale == 1:
                return ctx, mask, 1
            drop = mask[:, 0]
            if scale == 1 and style_cfg_interval is not None:
                # Guide only text, holding the reference fixed in both branches.
                branches = [ctx.drop(drop, ~drop), ctx]
            elif text == scale:
                branches = [ctx.drop(drop, drop), ctx]
            else:
                branches = [ctx.drop(drop, drop), ctx.drop(~drop, drop), ctx]
            context = Context(*(torch.cat([getattr(c, k) for c in branches]) for k in vars(ctx)))
            return context, mask.repeat(len(branches), 1), len(branches)

        guided = prepare(style)
        if style_cfg_interval is not None:
            unit = prepare(1.0) if style != 1 else guided

        def field(state, time):
            inside = style_cfg_interval is None or lo <= time <= hi
            context, valid, count = guided if inside else unit
            t = state.new_full((len(valid),), time)
            inputs = torch.cat([state] * count) if count > 1 else state
            v, p = self(inputs, t, context, valid)

            def guide(y):
                if y is None or count == 1:
                    return y
                if count == 2:
                    base, both = y.chunk(2)
                    return base + text * (both - base)
                empty, content, both = y.chunk(3)
                return empty + text * (content - empty) + style * (both - content)

            return guide(v), guide(p)

        i = 0
        while i < nfe:
            v, p = field(x, i / nfe)
            steps = 2 if solver != "euler" and i + 1 < nfe else 1
            dt = steps / nfe
            if steps == 2:
                if solver == "heun":
                    v2, p = field(x + dt * v, (i + 2) / nfe)
                    v = 0.5 * (v + v2)
                else:
                    v, p = field(x + v / nfe, (i + 1) / nfe)
            x = x + v * dt
            i += steps
        if self.pen_mode == "clean_bce":
            _, p = field(x, 1.0)
            x = torch.cat([x, (p.sigmoid() > threshold)[..., None]], -1)
        elif self.pen_mode == "factorized":
            x = torch.cat([x, (p > 0)[..., None]], -1)
        else:
            x[..., -1] = (x[..., -1] > (threshold if self.pen_mode == "joint_fm" else 0)).float()
        return x
