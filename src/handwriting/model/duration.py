"""Character duration regression and expansion onto stroke-token time."""

import torch
from torch import nn


class CharDurationPredictor(nn.Module):
    """Noncausal two-layer temporal convolution. Vocabulary index zero pads text."""

    def __init__(self, vocab_size, style_dim=32, hidden=192):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden // 2, padding_idx=0)
        self.layers = nn.ModuleList(
            [
                nn.Conv1d(hidden // 2 + style_dim, hidden, 3, padding=1),
                nn.Conv1d(hidden, hidden, 3, padding=1),
            ]
        )
        self.out = nn.Linear(hidden, 1)

    def forward(self, char_ids, s_global):
        mask = (char_ids != 0).unsqueeze(1)
        style = s_global[:, None].expand(-1, char_ids.size(1), -1)
        x = torch.cat([self.embedding(char_ids), style], -1).transpose(1, 2)
        for conv in self.layers:
            x = torch.nn.functional.gelu(conv(x * mask))
        return self.out(x.transpose(1, 2)).squeeze(-1).float() * mask[:, 0]

    @staticmethod
    def loss(log_pred, true_dur, mask):
        error = (log_pred - true_dur.float().clamp_min(1).log()).abs()
        return (error * mask).sum() / mask.sum().clamp_min(1)


def compute_char_durations(char_ids, text_len):
    """Count aligned tokens by zero-based transcript position, ignoring -1."""
    ids = torch.as_tensor(char_ids, dtype=torch.long)
    counts = torch.zeros(*ids.shape[:-1], text_len + 1, device=ids.device)
    return counts.scatter_add_(-1, ids + 1, torch.ones_like(ids, dtype=torch.float32))[..., 1:]


def build_alignment_track(
    char_ids_seq, durations, total_len, mode="soft_gaussian", boundary_jitter=0.0
):
    """Return (B,T,M) text weights and (B,T,2) phases (only tau for none).

    Durations of zero denote padding. Sample at token centers, preserving each
    example's total duration under jitter. Padded time steps have zero weight.
    """
    if mode not in ("hard", "soft_gaussian", "none") or not 0 <= boundary_jitter < 1:
        raise ValueError("invalid alignment mode or jitter")
    if durations.ndim != 2 or char_ids_seq.shape != durations.shape:
        raise ValueError("expected matching (batch, characters) arrays")
    lengths = durations.float().clamp_min(0)
    valid = lengths > 0
    total = lengths.sum(1, keepdim=True)
    if boundary_jitter:
        lengths = lengths * (1 + boundary_jitter * (2 * torch.rand_like(lengths) - 1))
        lengths = lengths * (total / lengths.sum(1, keepdim=True).clamp_min(1e-6))
    index = torch.arange(total_len, device=lengths.device, dtype=torch.float32)[None, :, None]
    time_mask = index < total.round()[:, None]
    tau = index / total[:, None].clamp_min(1)
    if mode == "none":
        q = valid.float() / valid.sum(1, keepdim=True).clamp_min(1)
        return q[:, None] * time_mask, tau * time_mask
    end = lengths.cumsum(1)[:, None]
    start = end - lengths[:, None]
    t = index + 0.5
    active = (t >= start) & (t < end) & valid[:, None]
    phase = ((t - start) / lengths[:, None].clamp_min(1e-6) * active).sum(-1, keepdim=True)
    if mode == "hard":
        q = active.float()
    else:
        z = (t - (start + end) / 2) / (lengths[:, None] / 2).clamp_min(0.5)
        q = (-0.5 * z.square()).masked_fill(~valid[:, None], -1e30).softmax(-1)
    return q * time_mask, torch.cat((tau, phase.clamp(0, 1)), -1) * time_mask
