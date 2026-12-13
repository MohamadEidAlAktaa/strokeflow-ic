"""Batch-first R1 recognizer, Unicode edit metrics and log-space CTC alignment."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CharVocab:
    blank_id = 0
    unk_id = 1

    def __init__(self, texts):
        chars = {c for item in texts for c in getattr(item, "text", item)}
        self.tokens = ["<blank>", "<unk>", *sorted(chars)]
        self.ids = {token: i for i, token in enumerate(self.tokens)}

    def __len__(self):
        return len(self.tokens)

    def encode(self, text):
        return [self.ids.get(c, self.unk_id) for c in text]

    def decode(self, ids):
        # Count an unknown as one codepoint in downstream edit distances.
        return "".join("�" if i == self.unk_id else self.tokens[i] for i in ids if i)


def decode_greedy(log_probs, vocab, lengths=None):
    """Collapse repeated labels before removing blanks, excluding padded frames."""
    paths = torch.as_tensor(log_probs).argmax(-1).cpu()
    if paths.ndim == 1:
        paths = paths[None]
    lengths = [paths.size(1)] * len(paths) if lengths is None else lengths
    return [
        vocab.decode(torch.unique_consecutive(p[: int(n)]).tolist())
        for p, n in zip(paths, lengths, strict=True)
    ]


def _sinusoidal_pe(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    half = dim // 2
    freq = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / half))
    angles = pos * freq[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=-1).to(dtype)


class _HTRBlock(nn.Module):
    """Padding-invariant Conv + Multi-Head Attention block (MPS-native, no RNN kernels)."""

    def __init__(self, dim: int = 192, heads: int = 4, mlp_dim: int = 512):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm_c = nn.LayerNorm(dim)
        self.dwconv = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.pwconv = nn.Conv1d(dim, dim, 1)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim))

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # valid: (B, T) bool
        bsz, seq, dim = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        hd = dim // self.heads
        q = q.view(bsz, seq, self.heads, hd).transpose(1, 2)
        k = k.view(bsz, seq, self.heads, hd).transpose(1, 2)
        v = v.view(bsz, seq, self.heads, hd).transpose(1, 2)
        # Allow padded queries to attend to valid keys (output gets zeroed after).
        attn_mask = valid[:, None, None, :].expand(bsz, 1, seq, seq)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(bsz, seq, dim)
        x = (x + self.proj(out)) * valid[:, :, None]
        c = (self.norm_c(x) * valid[:, :, None]).transpose(1, 2)
        c = self.pwconv(F.gelu(self.dwconv(c))).transpose(1, 2)
        x = (x + c) * valid[:, :, None]
        x = (x + self.ffn(self.norm2(x))) * valid[:, :, None]
        return x


class OnlineCTCHTR(nn.Module):
    """Return (B,T',V) log probabilities and CPU output lengths, T'=ceil(T/2)."""

    def __init__(self, vocab: CharVocab):
        super().__init__()
        self.vocab = vocab
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(3, 96, 5, padding=2),
                nn.Conv1d(96, 160, 5, stride=2, padding=2),
                nn.Conv1d(160, 192, 3, padding=1),
            ]
        )
        self.blocks = nn.ModuleList([_HTRBlock(192, heads=4, mlp_dim=512) for _ in range(4)])
        self.norm = nn.LayerNorm(192)
        self.classifier = nn.Linear(192, len(vocab))

    def forward(self, x, lengths=None):
        if lengths is None:
            lengths = torch.full((len(x),), x.size(1), dtype=torch.long)
        lengths = torch.as_tensor(lengths, dtype=torch.long, device="cpu")
        if lengths.shape != (len(x),) or (lengths <= 0).any() or (lengths > x.size(1)).any():
            raise ValueError("expected one positive unpadded length per sequence")
        x = x.transpose(1, 2)
        for conv in self.convs:
            mask = (
                torch.arange(x.size(-1), device=x.device)[None, :] >= lengths.to(x.device)[:, None]
            )
            x = F.gelu(conv(x.masked_fill(mask[:, None], 0)))
            lengths = (lengths + conv.stride[0] - 1) // conv.stride[0]
        h = x.transpose(1, 2)
        valid = torch.arange(h.size(1), device=h.device)[None, :] < lengths.to(h.device)[:, None]
        h = (h + _sinusoidal_pe(h.size(1), h.size(2), h.device, h.dtype)[None, :, :]) * valid[
            :, :, None
        ]
        for block in self.blocks:
            h = block(h, valid)
        features = self.norm(h)
        return self.classifier(features).log_softmax(-1), lengths

    def decode_greedy(self, log_probs, lengths=None):
        return decode_greedy(log_probs, self.vocab, lengths)


def ctc_loss(log_probs, targets, input_lengths, target_lengths):
    """CPU float32 CTC keeps the differentiable copy back to the backbone."""
    return F.ctc_loss(
        log_probs.transpose(0, 1).to("cpu", torch.float32),
        targets.cpu(),
        input_lengths.cpu(),
        target_lengths.cpu(),
        blank=0,
    )


def _edit_counts(pred, ref, seen_chars):
    """Return (errors, support) for seen and unseen reference positions.

    Prefer diagonal edits on ties. An insertion belongs to the preceding
    reference position, or the first one for leading insertions.
    """
    n, m = len(ref), len(pred)
    dp = [list(range(m + 1))]
    for i, r in enumerate(ref, 1):
        row = [i]
        for j, p in enumerate(pred, 1):
            row.append(min(row[-1] + 1, dp[-1][j] + 1, dp[-1][j - 1] + (p != r)))
        dp.append(row)
    seen = sum(c in seen_chars for c in ref)
    counts = np.array([[0, seen], [0, n - seen]])
    i, j = n, m
    while i or j:
        group = int(not ref or ref[max(i - 1, 0)] not in seen_chars)
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != pred[j - 1]):
            counts[group, 0] += ref[i - 1] != pred[j - 1]
            i -= 1
            j -= 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            counts[group, 0] += 1
            i -= 1
        else:
            counts[group, 0] += 1
            j -= 1
    return counts


def compute_cer(pred, ref):
    return int(_edit_counts(pred, ref, set())[:, 0].sum()) / max(1, len(ref))


def compute_seen_unseen_cer(pred, ref, seen_chars):
    """Return (seen CER, unseen CER). Empty groups have zero rate without errors."""
    return tuple(
        int(errors) / max(1, int(total)) for errors, total in _edit_counts(pred, ref, seen_chars)
    )


def forced_align(log_probs, target_ids):
    """Viterbi CTC spans [start, end) in unpadded output frames, excluding blanks."""
    p = torch.as_tensor(log_probs).detach().float().cpu().numpy()
    ids = torch.as_tensor(target_ids, dtype=torch.long).cpu().numpy()
    if p.ndim != 2 or ids.ndim != 1 or (ids <= 0).any() or (ids >= p.shape[1]).any():
        raise ValueError("expected (time, vocab) and valid nonblank label IDs")
    if not len(ids):
        return []
    if len(p) < len(ids) + np.count_nonzero(ids[1:] == ids[:-1]):
        raise ValueError("too few CTC frames for transcript including repeated labels")
    labels = np.zeros(2 * len(ids) + 1, dtype=int)
    labels[1::2] = ids
    skip = np.r_[False, False, (labels[2:] != 0) & (labels[2:] != labels[:-2])]
    scores = np.full(len(labels), -np.inf)
    scores[0] = 0
    back = np.empty((len(p), len(labels)), np.uint8)
    choices = np.full((3, len(labels)), -np.inf)
    for t, frame in enumerate(p):
        choices[0] = scores
        choices[1, 1:] = scores[:-1]
        choices[2, 2:] = scores[:-2]
        choices[2, ~skip] = -np.inf
        back[t] = choices.argmax(0)
        scores = choices.max(0) + frame[labels]
    state = len(labels) - 2 + int(scores[-1] > scores[-2])
    if not np.isfinite(scores[state]):
        raise ValueError("no finite CTC alignment")
    spans = [[len(p), 0] for _ in ids]
    for t in reversed(range(len(p))):
        if state % 2:
            span = spans[state // 2]
            span[0] = t
            if not span[1]:
                span[1] = t + 1
        state -= int(back[t, state])
    return [tuple(span) for span in spans]
