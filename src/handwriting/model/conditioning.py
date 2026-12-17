"""Shared text, reference and duration handling for the two generators."""

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from ..data.cache import CachedStroke
from ..eval.online_htr import CharVocab, forced_align
from ..repr.abs_coords import (
    GEOM_DIMS,
    ChannelStats,
    decode_r1_abs,
    decode_r2_abs,
    encode_r1_abs,
    encode_r2_abs,
)
from ..repr.metrics import moment_vector
from ..repr.r1_arclength import decode_r1, encode_r1, resample_polyline
from ..repr.r2_bezier import continuous_to_r2, decode_r2, encode_r2_with_chars, r2_to_continuous
from ..schema import CanonicalStrokeSample
from .duration import CharDurationPredictor, build_alignment_track, compute_char_durations
from .style_encoder import FactorizedStyleEncoder


@dataclass
class Batch:
    ref: torch.Tensor
    ref_mask: torch.Tensor
    ref_ids: torch.Tensor
    ref_phase: torch.Tensor
    text: torch.Tensor
    target: torch.Tensor | None = None
    mask: torch.Tensor | None = None
    durations: torch.Tensor | None = None
    full_lengths: torch.Tensor | None = None
    target_start: int = 0
    moments: torch.Tensor | None = None
    real_variance: torch.Tensor | None = None
    writer_ids: torch.Tensor | None = None
    char_starts: torch.Tensor | None = None
    full_ref: torch.Tensor | None = None
    full_ref_mask: torch.Tensor | None = None
    prefix_indices: torch.Tensor | None = None
    oracle_durations: list[torch.Tensor] | None = None


def encode(sample, representation, stats=None, step=0.1):
    if isinstance(sample, CachedStroke):
        if (
            stats is None
            or sample.geom.shape[1] != len(stats.mean)
            or not math.isclose(sample.w_bar, stats.w_bar, rel_tol=1e-6)
        ):
            raise ValueError("cached stroke incompatible with model statistics")
        seq, ids = stats.normalize(sample.geom, sample.pen), sample.char_ids
    elif representation == "r1_abs":
        seq, ids = encode_r1_abs(sample, stats, step)
    elif representation == "r2_abs":
        seq, ids = encode_r2_abs(sample, stats)
    elif representation == "r1":
        seq, ids = encode_r1(sample)
        if ids is None:
            ids = np.full(len(seq), -1)
    else:
        tokens, ids = encode_r2_with_chars(sample)
        seq = r2_to_continuous(tokens)
    return torch.from_numpy(seq), torch.as_tensor(ids, dtype=torch.long)


def decode(tokens, representation, text, writer_id, stats=None):
    seq = tokens.detach().float().cpu().numpy()
    if representation == "r1_abs":
        xy_lift = decode_r1_abs(seq, len(text), stats)
    elif representation == "r2_abs":
        xy_lift = decode_r2_abs(seq, len(text), stats)
    elif representation == "r1":
        xy_lift = decode_r1(seq)
        xy_lift[-1, 2] = 1
    else:
        xy_lift = decode_r2(continuous_to_r2(seq))
    points = np.column_stack((xy_lift[:, :2], np.zeros(len(xy_lift)), xy_lift[:, 2]))
    return CanonicalStrokeSample(writer_id, "generated", text, points, source=representation)


def _mask(sequences, width, device):
    lengths = torch.tensor(list(map(len, sequences)), device=device)
    return torch.arange(width, device=device)[None] < lengths[:, None]


def _reference(sample, vocab, representation, stats, step):
    seq, indices = encode(sample, representation, stats, step)
    # Zero identifies unaligned tokens and padding. Phase resets at word boundaries.
    ids = torch.tensor([0, *vocab.encode(sample.text)])[indices + 1]
    t = torch.arange(len(seq))
    tau = t / max(1, len(seq))
    _, runs, counts = torch.unique_consecutive(indices, return_inverse=True, return_counts=True)
    starts = counts.cumsum(0) - counts
    phi = (t + 0.5 - starts[runs]) / counts[runs]
    phi[indices < 0] = 0
    return seq, ids, torch.stack((tau, phi), -1)


def _prefix_indices(lengths, budget, random_window=False):
    """Allocate tokens round-robin, then keep each phrase's slice contiguous."""
    if random_window and len(lengths) <= 2:
        # Preserve a contiguous crop when a single window can span both phrases.
        lo, hi = 0, sum(lengths) - budget
        if len(lengths) == 2 and budget > 1:
            lo = max(lo, lengths[0] - budget + 1)
            hi = min(hi, lengths[0] - 1)
        start = int(torch.randint(lo, hi + 1, ()))
        return torch.arange(start, start + budget)
    counts = [0] * len(lengths)
    # Spend short phrases' unused shares on longer phrases.
    for j, i in enumerate(sorted(range(len(lengths)), key=lengths.__getitem__)):
        remaining = len(lengths) - j
        if lengths[i] > budget // remaining:
            break
        counts[i] = lengths[i]
        budget -= lengths[i]
    active = [i for i, count in enumerate(counts) if not count]
    if active:
        share, extra = divmod(budget, len(active))
        if not share:
            active = [active[j * len(active) // budget] for j in range(budget)]
        for j, i in enumerate(active):
            counts[i] = share + (j < extra)
    starts = np.cumsum([0, *lengths[:-1]])
    if random_window:
        starts += (torch.rand(len(lengths)).numpy() * (np.subtract(lengths, counts) + 1)).astype(
            int
        )
    return torch.cat([torch.arange(a, a + n) for a, n in zip(starts, counts)])


class _TextBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(dim, dim, 5, padding=2), nn.GELU(), nn.Conv1d(dim, dim, 1)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, padding):
        x = x.masked_fill(padding, 0)
        residual = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(x + residual).masked_fill(padding, 0)


class ConditionedGenerator(nn.Module):
    """Prepare a list of (reference words, target word) pairs or a single prompt."""

    def __init__(
        self,
        vocab,
        representation,
        style_width,
        text_dim,
        max_seq_len,
        alignment,
        *,
        stats=None,
        step=0.10,
        style_dim=32,
        bn_neck=False,
        num_train_writers=0,
        scale=24.0,
        margin=0.25,
        margin_warmup_steps=500,
        text_encoder_layers: int = 0,
        word_boundary_embed: bool = False,
    ):
        super().__init__()
        if representation not in ("r1", "r2", *GEOM_DIMS) or max_seq_len < 2:
            raise ValueError("invalid representation or sequence length")
        self.vocab = vocab if vocab is not None else CharVocab([chr(i) for i in range(32, 127)])
        self.representation = representation
        self.in_dim = 3 if representation.startswith("r1") else 7
        self.absolute = representation in GEOM_DIMS
        self.step = step
        self.max_target_len = max_seq_len - 1
        self.stats = None
        if self.absolute:
            if stats is None or stats.representation != representation or step <= 0:
                raise ValueError("absolute models require matching ChannelStats and positive step")
            self.register_buffer("stats_mean", torch.tensor(stats.mean))
            self.register_buffer("stats_std", torch.tensor(stats.std))
            self.register_buffer("w_bar", torch.tensor(stats.w_bar))
            self._refresh_stats(self, None)
            self.register_load_state_dict_post_hook(self._refresh_stats)
        self.alignment = alignment
        self.max_seq_len = max_seq_len
        self.style_encoder = FactorizedStyleEncoder(
            self.in_dim,
            style_width,
            style_dim,
            bn_neck=bn_neck,
            num_train_writers=num_train_writers,
            scale=scale,
            margin=margin,
            margin_warmup_steps=margin_warmup_steps,
        )
        self.writer_indices = {}
        self.duration = CharDurationPredictor(len(self.vocab), style_dim)
        initial = {"r1": 40, "r1_abs": 2 / step, "r2": 6, "r2_abs": 6}
        nn.init.constant_(self.duration.out.bias, math.log(initial[representation]))
        self.embedding = nn.Embedding(len(self.vocab), text_dim, padding_idx=0)
        self.text_encoder = nn.ModuleList(_TextBlock(text_dim) for _ in range(text_encoder_layers))
        self.boundary_embed = (
            nn.Embedding(4, text_dim) if word_boundary_embed and " " in self.vocab.ids else None
        )
        self.moment_loss_weight = self.var_reg_weight = self.supcon_loss_weight = 0.0

    @staticmethod
    def _refresh_stats(model, incompatible_keys):
        # Keep NumPy preprocessing off the accelerator, including after checkpoint reload.
        model.stats = ChannelStats(
            model.representation,
            model.w_bar.item(),
            model.stats_mean.cpu().numpy(),
            model.stats_std.cpu().numpy(),
        )

    @property
    def device(self):
        return self.embedding.weight.device

    def _pad(self, rows):
        return pad_sequence(rows, batch_first=True).to(self.device)

    def prompt(self, references, texts, *, style_refs=None):
        if not all(texts):
            raise ValueError("expected nonempty target text")
        rows, full, indices = [], [], []
        for refs in references:
            words = [
                _reference(s, self.vocab, self.representation, self.stats, self.step)
                for s in refs
                if len(s.pen if isinstance(s, CachedStroke) else s.points)
            ]
            if not words:
                raise ValueError("each prompt needs some ink")
            row = tuple(torch.cat(parts) for parts in zip(*words))
            length = len(row[0])
            full.append(row[0])
            budget = getattr(self, "max_ref_len", length)
            if length > budget:
                index = _prefix_indices(
                    [len(word[0]) for word in words],
                    budget,
                    self.training and self.random_ref_window,
                )
                row = tuple(x[index] for x in row)
            else:
                index = torch.arange(length)
            indices.append(index)
            rows.append(row)
        strokes, labels, phases = zip(*rows)
        ref = self._pad(strokes)
        batch = Batch(
            ref,
            _mask(strokes, ref.size(1), self.device),
            self._pad(labels),
            self._pad(phases),
            self._pad([torch.tensor(self.vocab.encode(t)) for t in texts]),
        )
        if style_refs is not None:
            batch.full_ref, batch.full_ref_mask = self._style_pool(style_refs, len(rows))
        elif any(len(s) > len(i) for s, i in zip(full, indices)):
            batch.full_ref = self._pad(full)
            batch.full_ref_mask = _mask(full, batch.full_ref.size(1), self.device)
            batch.prefix_indices = self._pad(indices)
        return batch

    def _style_pool(self, style_refs, size):
        """Accept a flat pool for one writer or one pool per batch row."""
        if style_refs and isinstance(style_refs[0], (CanonicalStrokeSample, CachedStroke)):
            style_refs = [style_refs]
        if len(style_refs) != size:
            raise ValueError("expected one style pool per prompt")
        rows = []
        for refs in style_refs:
            ink = [
                encode(s, self.representation, self.stats, self.step)[0]
                for s in refs
                if len(s.pen if isinstance(s, CachedStroke) else s.points)
            ]
            if not ink:
                raise ValueError("each style pool needs some ink")
            rows.append(torch.cat(ink))
        pooled = self._pad(rows)
        return pooled, _mask(rows, pooled.size(1), self.device)

    def encode_prompt(self, batch, *, style_refs=None):
        """Pool all reference ink and gather local features at the selected positions."""
        if style_refs is not None:
            full, mask = self._style_pool(style_refs, len(batch.ref))
        elif batch.full_ref is None:
            return self.style_encoder(batch.ref, batch.ref_mask)
        else:
            full, mask = batch.full_ref, batch.full_ref_mask
        style, moments, features = self.style_encoder(full, mask)
        if style_refs is not None or batch.prefix_indices is None:
            # A separately selected prefix need not be a slice of the style pool.
            return style, moments, self.style_encoder(batch.ref, batch.ref_mask)[2]
        index = batch.prefix_indices[..., None].expand(-1, -1, features.size(-1))
        return style, moments, features.gather(1, index)

    def sample(self, ref_samples, text, **options):
        """Generate a canonical sample from a reference list and a transcript."""
        return self.sample_many(ref_samples, [text], **options)[0]

    @torch.no_grad()
    def sample_many(
        self,
        ref_samples,
        texts,
        *,
        decode_guardrails=False,
        oracle_durations=None,
        style_refs=None,
        **options,
    ):
        """Reuse the writer's tokens and style for independent target words."""
        if not texts or not all(texts):
            raise ValueError("expected nonempty target text")
        batch = self.prompt([ref_samples], [texts[0]], style_refs=style_refs)
        if oracle_durations is not None:
            if len(oracle_durations) != len(texts):
                raise ValueError("expected one duration vector per query")
            batch.oracle_durations = oracle_durations
            self._set_query(batch, texts[0], 0)
        reference = self.encode_prompt(batch)
        samples = []
        draws = self._draws(batch, reference, texts, **options)
        for text, (tokens, starts) in zip(texts, draws, strict=True):
            tokens = tokens.float().cpu()
            raw = tokens[:, -1].mean().item()
            if decode_guardrails:
                self._guardrails(tokens, text, starts.cpu())
            sample = decode(tokens, self.representation, text, ref_samples[0].writer_id, self.stats)
            sample.meta.update(lift_rate_raw=raw, decode_guardrails=decode_guardrails)
            samples.append(sample)
        return samples

    def _set_query(self, batch, text, index):
        batch.text = torch.tensor([self.vocab.encode(text)], device=self.device)
        if batch.oracle_durations is not None:
            counts = torch.as_tensor(batch.oracle_durations[index], dtype=torch.float32)
            if (
                counts.shape != (len(text),)
                or not counts.isfinite().all()
                or (counts < 0).any()
                or counts.sum() < 1
            ):
                raise ValueError("expected nonnegative aligned durations with at least one token")
            batch.durations = counts[None].to(self.device)

    def _draws(self, batch, reference, texts, **options):
        for i, text in enumerate(texts):
            if i:
                self._set_query(batch, text, i)
            tokens = self._sample_tokens(batch, reference, **options)
            yield tokens, batch.char_starts[0]

    def _guardrails(self, tokens, text, starts):
        """Break implausible chords and word boundaries in physical coordinates."""
        n = len(tokens)
        if n < 2:
            return
        if self.absolute:
            xy = tokens[:, :2] * torch.from_numpy(self.stats.std[:2]) + torch.from_numpy(
                self.stats.mean[:2]
            )
            xy[:, 0] += torch.linspace(0, len(text) * self.stats.w_bar, n)
            delta = xy.diff(dim=0)
        else:
            delta = tokens[1:, :2]
        jumps = delta.norm(dim=-1)
        breaks = jumps > 3.5 * jumps.quantile(0.5)
        for i, char in enumerate(text):
            if i and text[i - 1].isspace() and not char.isspace() and 0 < starts[i] < n:
                breaks[starts[i] - 1] = True
        # R2 moves start a stroke, R1 lifts end the preceding stroke.
        pen = tokens[1:, -1] if self.representation.startswith("r2") else tokens[:-1, -1]
        pen[breaks] = 1

    def prepare_cached_batch(self, pairs):
        """Use packed samples for references and targets without any curve fitting."""
        pairs = list(pairs)
        if not self.absolute or not all(
            isinstance(s, CachedStroke) for refs, target in pairs for s in (*refs, target)
        ):
            raise ValueError("expected absolute cached pairs")
        batch = self.prepare_batch(pairs)
        if self.device.type == "mps":
            # Reuse Metal graphs across batches with different longest phrases.
            width = batch.target.size(1)
            extra = min((-width) % 32, self.max_target_len - width)
            batch.target = nn.functional.pad(batch.target, (0, 0, 0, extra))
            batch.mask = nn.functional.pad(batch.mask, (0, extra))
            extra = (-batch.text.size(1)) % 16
            batch.text = nn.functional.pad(batch.text, (0, extra))
            batch.durations = nn.functional.pad(batch.durations, (0, extra))
        return batch

    def prepare_batch(self, pairs):
        refs, targets = zip(*pairs)
        batch = self.prompt(refs, [s.text for s in targets])
        sequences, counts, lengths = [], [], []
        for sample in targets:
            seq, ids = encode(sample, self.representation, self.stats, self.step)
            if not len(seq):
                raise ValueError("empty target")
            lengths.append(len(seq))
            sequences.append(seq[: self.max_target_len])
            counts.append(compute_char_durations(ids, len(sample.text)))
        batch.target = self._pad(sequences)
        batch.mask = _mask(sequences, batch.target.size(1), self.device)
        batch.durations = self._pad(counts)
        batch.full_lengths = torch.tensor(lengths, device=self.device)[:, None]
        if self.training and (self.style_encoder.classifier is not None or self.supcon_loss_weight):
            # The runner preassigns the complete frozen training partition. Standalone
            # training assigns contiguous IDs once, preserving them across batches.
            labels = [
                self.writer_indices.setdefault(s.writer_id, len(self.writer_indices))
                for s in targets
            ]
            if (
                self.style_encoder.classifier is not None
                and max(labels) >= self.style_encoder.classifier.out_features
            ):
                raise ValueError("num_train_writers is smaller than the training writer set")
            batch.writer_ids = torch.tensor(labels, device=self.device)
        if self.moment_loss_weight or self.var_reg_weight:
            values = [
                np.stack(
                    [s.moments if isinstance(s, CachedStroke) else moment_vector(s) for s in group]
                )
                for group in refs
            ]
            batch.moments = torch.tensor(
                np.stack([v.mean(0) for v in values]), device=self.device, dtype=torch.float32
            )
            batch.real_variance = torch.tensor(
                np.stack([v.var(0) for v in values]), device=self.device, dtype=torch.float32
            )
        return batch

    def target_track(self, batch, style, jitter=0.0):
        log_dur = None if batch.oracle_durations is not None else self.duration(batch.text, style)
        valid = batch.text != 0
        # BRUSH spaces have no pen samples. Giving each a mandatory token at
        # inference lengthens the sequence relative to its training alignment.
        if self.absolute and " " in self.vocab.ids:
            ink = valid & (batch.text != self.vocab.ids[" "])
            valid = torch.where(ink.any(1, keepdim=True), ink, valid)
        if batch.target is None:
            durations = (
                batch.durations
                if batch.oracle_durations is not None
                else log_dur.clamp(0, math.log(self.max_seq_len)).exp().round() * valid
            )
            width = min(self.max_target_len, int(durations.sum().item()))
            lengths = width
            loss = None
        else:
            width = batch.target.size(1) + batch.target_start
            loss = self.duration.loss(
                log_dur, batch.durations, valid & (batch.durations.sum(1, keepdim=True) > 0)
            )
            durations = batch.durations.clamp_min(1) * valid
            # Spread unlabelled connectors proportionally over the word.
            lengths = batch.full_lengths
        durations = durations * (lengths / durations.sum(1, keepdim=True).clamp_min(1))
        if batch.target is None:
            batch.char_starts = (durations.cumsum(1) - durations).round().long()
        q, phase = build_alignment_track(batch.text, durations, width, self.alignment, jitter)
        # Spaces carry context even when their own duration is zero.
        h_text = self.embedding(batch.text)
        if self.text_encoder or self.boundary_embed is not None:
            padding = batch.text.eq(0)
            for block in self.text_encoder:
                h_text = block(h_text, padding.unsqueeze(-1))
            if self.boundary_embed is not None:
                space = batch.text.eq(self.vocab.ids[" "]).long()
                prev = nn.functional.pad(space[:, :-1], (1, 0))
                following = nn.functional.pad(space[:, 1:], (0, 1))
                boundary = (prev + 2 * following).masked_fill(padding, 0)
                h_text = h_text + self.boundary_embed(boundary).masked_fill(padding[..., None], 0)
        track = torch.cat((q @ h_text, phase), -1)
        return track[:, batch.target_start :], loss


@torch.no_grad()
def align_reference(sample, htr, confidence=0.5):
    """Use CTC on unsegmented prompts. Unreliable transcripts keep a blank track."""

    if sample.char_ids is not None or not sample.text or not len(sample.points):
        return sample
    ids = htr.vocab.encode(sample.text)
    if htr.vocab.unk_id in ids:
        return sample
    x = torch.from_numpy(encode_r1(sample)[0]).to(next(htr.parameters()).device)
    probs, lengths = htr(x[None])
    frames = probs[0, : int(lengths[0])].cpu()
    try:
        spans = forced_align(frames, ids)
    except ValueError:
        return sample
    score = np.mean([frames[a:b, c].exp().max().item() for (a, b), c in zip(spans, ids)])
    if score < confidence:
        return sample
    # CTC runs at stride two. Split blank gaps halfway between adjacent labels.
    boundaries = [a[1] + b[0] for a, b in zip(spans, spans[1:])]
    _, nearest = resample_polyline(sample)
    positions = np.interp(np.arange(len(sample.points)), nearest, np.arange(len(nearest)))
    return replace(sample, char_ids=np.searchsorted(boundaries, positions, side="right"))
