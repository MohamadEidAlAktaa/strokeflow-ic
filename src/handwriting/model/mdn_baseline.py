"""Teacher-forced R1 baseline with correlated bivariate Gaussian mixtures."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .conditioning import ConditionedGenerator


class MDNBaseline(ConditionedGenerator):
    def __init__(
        self, vocab=None, *, hidden=448, mixtures=20, style_width=128, text_dim=64, max_seq_len=1024
    ):
        super().__init__(vocab, "r1", style_width, text_dim, max_seq_len, "soft_gaussian")
        self.gru = nn.GRU(3 + 32 + text_dim + 2, hidden, 2, batch_first=True)
        self.head = nn.Linear(hidden, 6 * mixtures + 1)
        # Start on the scale of R1 steps, allowing broad components for jumps.
        with torch.no_grad():
            self.head.bias[:-1].view(6, mixtures)[3:5].fill_(-2.5)
            self.head.bias[-1] = -2.5

    def _context(self, batch, reference):
        style, _, _ = reference
        track, duration = self.target_track(
            batch, style, 0.15 if self.training and batch.target is not None else 0
        )
        return torch.cat([track, style[:, None].expand(-1, track.size(1), -1)], -1), duration

    def _predict(self, previous, context, state=None):
        # cuDNN recurrent kernels do not universally support bf16.
        with torch.autocast(previous.device.type, enabled=False):
            hidden, state = self.gru(torch.cat((previous, context), -1).float(), state)
        params = self.head(hidden).float()
        pi, x, y, sx, sy, rho = params[..., :-1].chunk(6, -1)
        return (
            pi,
            x,
            y,
            sx.clamp(-7, 3),
            sy.clamp(-7, 3),
            rho.tanh() * 0.999,
            params[..., -1],
        ), state

    def forward(self, batch):
        context, duration = self._context(batch, self.style_encoder(batch.ref, batch.ref_mask))
        previous = F.pad(batch.target[:, :-1], (0, 0, 1, 0))
        return self._predict(previous, context)[0], duration

    def loss(self, batch):
        (pi, x, y, sx, sy, rho, p), duration = self(batch)
        dx = (batch.target[..., 0, None] - x) * (-sx).exp()
        dy = (batch.target[..., 1, None] - y) * (-sy).exp()
        det = 1 - rho.square()
        z = dx.square() + (dy - rho * dx).square() / det
        log_pdf = -math.log(2 * math.pi) - sx - sy - 0.5 * (det.log() + z)
        nll = -torch.logsumexp(pi.log_softmax(-1) + log_pdf, -1)
        nll += F.binary_cross_entropy_with_logits(p, batch.target[..., 2], reduction="none")
        nll = (nll * batch.mask).sum() / batch.mask.sum()
        return dict(loss=nll + duration, nll=nll, duration=duration)

    def _sample_tokens(self, batch, reference, *, bias=1.0):
        if bias < 0:
            raise ValueError("bias must be nonnegative")
        context, _ = self._context(batch, reference)
        previous = context.new_zeros(1, 1, 3)
        state = None
        tokens = []
        for track in context.split(1, dim=1):
            (pi, x, y, sx, sy, rho, p), state = self._predict(previous, track, state)
            choice = torch.multinomial(((1 + bias) * pi[0]).softmax(-1), 1)
            x, y, sx, sy, rho = [v[0].gather(-1, choice) for v in (x, y, sx, sy, rho)]
            a, b = torch.randn(2, 1, 1, device=self.device)
            dx = x + (sx - bias).exp() * a
            dy = y + (sy - bias).exp() * (rho * a + (1 - rho.square()).sqrt() * b)
            previous = torch.stack([dx, dy, torch.bernoulli(p.sigmoid())], -1)
            tokens.append(previous)
        return torch.cat(tokens, 1)[0]
