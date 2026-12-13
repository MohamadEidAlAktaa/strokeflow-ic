"""Width-free writer style from masked reference trajectories."""

from torch import nn


class FactorizedStyleEncoder(nn.Module):
    """Return global style, geometric moment predictions and local features.

    Masks are True on real tokens. An empty prompt has zero global style.
    """

    def __init__(self, in_dim=3, d=256, style_dim=32):
        super().__init__()
        self.input = nn.Linear(in_dim, d)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Conv1d(d, d, 9, padding=4), nn.GELU(), nn.Conv1d(d, d, 1))
            for _ in range(4)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in self.layers)
        self.pool = nn.Linear(d, 1)
        self.style = nn.Linear(d, style_dim)
        self.moments = nn.Linear(style_dim, 4)

    def forward(self, tokens, mask):
        valid = mask.unsqueeze(-1)
        x = self.input(tokens).float().masked_fill(~valid, 0)
        for layer, norm in zip(self.layers, self.norms):
            residual = layer(x.transpose(1, 2)).transpose(1, 2)
            x = norm(x + residual.float()).masked_fill(~valid, 0)
        scores = self.pool(x).float().masked_fill(~valid, -1e30)
        pooled = (scores.softmax(1) * x).sum(1)
        style = self.style(pooled).float() * mask.any(1, keepdim=True)
        return style, self.moments(style).float(), x
