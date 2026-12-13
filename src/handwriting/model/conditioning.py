"""Shared text, reference and duration handling for the two generators."""

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from ..eval.online_htr import CharVocab, forced_align
from ..eval.suite import moment_vector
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


def encode(sample, representation):
    if representation == "r1":
        seq, ids = encode_r1(sample)
        if ids is None:
            ids = np.full(len(seq), -1)
    else:
        tokens, ids = encode_r2_with_chars(sample)
        seq = r2_to_continuous(tokens)
    return torch.from_numpy(seq), torch.as_tensor(ids, dtype=torch.long)


def decode(tokens, representation, text, writer_id):
    seq = tokens.detach().float().cpu().numpy()
    if representation == "r1":
        xy_lift = decode_r1(seq)
        xy_lift[-1, 2] = 1
    else:
        xy_lift = decode_r2(continuous_to_r2(seq))
    points = np.column_stack((xy_lift[:, :2], np.zeros(len(xy_lift)), xy_lift[:, 2]))
    return CanonicalStrokeSample(writer_id, "generated", text, points, source=representation)


def _mask(sequences, width, device):
    lengths = torch.tensor(list(map(len, sequences)), device=device)
    return torch.arange(width, device=device)[None] < lengths[:, None]


def _reference(sample, vocab, representation):
    seq, indices = encode(sample, representation)
    # Zero identifies unaligned tokens and padding. Phase resets at word boundaries.
    ids = torch.tensor([0, *vocab.encode(sample.text)])[indices + 1]
    t = torch.arange(len(seq))
    tau = t / max(1, len(seq))
    _, runs, counts = torch.unique_consecutive(indices, return_inverse=True, return_counts=True)
    starts = counts.cumsum(0) - counts
    phi = (t + 0.5 - starts[runs]) / counts[runs]
    phi[indices < 0] = 0
    return seq, ids, torch.stack((tau, phi), -1)


class ConditionedGenerator(nn.Module):
    """Prepare a list of (reference words, target word) pairs or a single prompt."""

    def __init__(self, vocab, representation, style_width, text_dim, max_seq_len, alignment):
        super().__init__()
        if representation not in ("r1", "r2") or max_seq_len < 2:
            raise ValueError("expected r1 or r2 and at least two token slots")
        self.vocab = vocab if vocab is not None else CharVocab([chr(i) for i in range(32, 127)])
        self.representation = representation
        self.in_dim = 3 if representation == "r1" else 7
        self.alignment = alignment
        self.max_seq_len = max_seq_len
        self.style_encoder = FactorizedStyleEncoder(self.in_dim, style_width)
        self.duration = CharDurationPredictor(len(self.vocab))
        nn.init.constant_(self.duration.out.bias, math.log(40 if representation == "r1" else 6))
        self.embedding = nn.Embedding(len(self.vocab), text_dim, padding_idx=0)
        self.moment_loss_weight = self.var_reg_weight = 0.0

    @property
    def device(self):
        return self.embedding.weight.device

    def _pad(self, rows):
        return pad_sequence(rows, batch_first=True).to(self.device)

    def prompt(self, references, texts):
        if not all(texts):
            raise ValueError("expected nonempty target text")
        rows = []
        for refs in references:
            words = [_reference(s, self.vocab, self.representation) for s in refs if len(s.points)]
            if not words:
                raise ValueError("each prompt needs some ink")
            rows.append(tuple(torch.cat(parts) for parts in zip(*words)))
        strokes, labels, phases = zip(*rows)
        ref = self._pad(strokes)
        return Batch(
            ref,
            _mask(strokes, ref.size(1), self.device),
            self._pad(labels),
            self._pad(phases),
            self._pad([torch.tensor(self.vocab.encode(t)) for t in texts]),
        )

    def sample(self, ref_samples, text, **options):
        """Generate a canonical sample from a reference list and a transcript."""
        return self.sample_many(ref_samples, [text], **options)[0]

    @torch.no_grad()
    def sample_many(self, ref_samples, texts, **options):
        """Reuse the writer's tokens and style for independent target words."""
        if not texts or not all(texts):
            raise ValueError("expected nonempty target text")
        batch = self.prompt([ref_samples], [texts[0]])
        reference = self.style_encoder(batch.ref, batch.ref_mask)
        samples = []
        for text in texts:
            batch.text = torch.tensor([self.vocab.encode(text)], device=self.device)
            tokens = self._sample_tokens(batch, reference, **options)
            samples.append(decode(tokens, self.representation, text, ref_samples[0].writer_id))
        return samples

    def prepare_batch(self, pairs):
        refs, targets = zip(*pairs)
        batch = self.prompt(refs, [s.text for s in targets])
        sequences, counts, lengths = [], [], []
        for sample in targets:
            seq, ids = encode(sample, self.representation)
            if not len(seq):
                raise ValueError("empty target")
            lengths.append(len(seq))
            sequences.append(seq[: self.max_seq_len - 1])
            counts.append(compute_char_durations(ids, len(sample.text)))
        batch.target = self._pad(sequences)
        batch.mask = _mask(sequences, batch.target.size(1), self.device)
        batch.durations = self._pad(counts)
        batch.full_lengths = torch.tensor(lengths, device=self.device)[:, None]
        if self.moment_loss_weight or self.var_reg_weight:
            values = [np.stack([moment_vector(s) for s in group]) for group in refs]
            batch.moments = torch.tensor(
                np.stack([v.mean(0) for v in values]), device=self.device, dtype=torch.float32
            )
            batch.real_variance = torch.tensor(
                np.stack([v.var(0) for v in values]), device=self.device, dtype=torch.float32
            )
        return batch

    def target_track(self, batch, style, jitter=0.0):
        log_dur = self.duration(batch.text, style)
        valid = batch.text != 0
        if batch.target is None:
            durations = log_dur.clamp(0, math.log(self.max_seq_len)).exp().round() * valid
            width = min(self.max_seq_len - 1, int(durations.sum().item()))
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
        q, phase = build_alignment_track(batch.text, durations, width, self.alignment, jitter)
        track = torch.cat((q @ self.embedding(batch.text), phase), -1)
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
