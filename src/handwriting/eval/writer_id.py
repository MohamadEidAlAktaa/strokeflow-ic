"""Writer style embeddings and open-set gallery evaluation."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_curve


class OnlineWriterEncoder(nn.Module):
    """Masked multi-scale R1 encoding. Labels index training writers only.

    Return normalized style, scaled cosine logits and predicted geometric
    moments (slant in degrees, aspect, lift ratio). Omit labels at inference.
    """

    def __init__(self, num_writers, margin=0.2, scale=24.0):
        super().__init__()
        self.margin, self.scale = margin, scale
        self.branches = nn.ModuleList(nn.Conv1d(3, 64, k, padding=k // 2) for k in (3, 7, 15))
        self.layers = nn.ModuleList(
            [
                nn.Conv1d(192, 256, 5, 2, 2),
                nn.Conv1d(256, 320, 5, 2, 2),
                nn.Conv1d(320, 384, 5, 1, 2),
            ]
        )
        self.norms = nn.ModuleList(nn.BatchNorm1d(c) for c in (192, 256, 320, 384))
        self.attention = nn.Sequential(nn.Conv1d(384, 96, 1), nn.Tanh(), nn.Conv1d(96, 1, 1))
        self.pool_norm = nn.BatchNorm1d(768)
        self.project = nn.Linear(768, 128)
        self.emb_norm = nn.BatchNorm1d(128)
        self.classifier = nn.Linear(128, num_writers, bias=False)
        self.moments = nn.Linear(128, 3)

    def forward(self, x, lengths=None, labels=None):
        if lengths is None:
            lengths = torch.full((len(x),), x.size(1), dtype=torch.long)
        lengths = torch.as_tensor(lengths, dtype=torch.long, device="cpu")
        if lengths.shape != (len(x),) or (lengths <= 0).any() or (lengths > x.size(1)).any():
            raise ValueError("expected one positive unpadded length per sequence")
        lengths = lengths.to(x.device)

        def padding(x):
            return (torch.arange(x.size(2), device=x.device)[None, :] >= lengths[:, None])[:, None]

        x = x.transpose(1, 2)
        x = x.masked_fill(padding(x), 0)
        x = torch.cat([conv(x) for conv in self.branches], dim=1)
        for i, norm in enumerate(self.norms):
            x = F.gelu(norm(x))
            mask = padding(x)
            x = x.masked_fill(mask, 0)
            if i < len(self.layers):
                conv = self.layers[i]
                x = conv(x)
                lengths = (lengths + conv.stride[0] - 1) // conv.stride[0]
        weights = self.attention(x).masked_fill(mask, -torch.inf).softmax(-1)
        mean = (x * weights).sum(-1)
        std = (((x - mean.unsqueeze(-1)).square() * weights).sum(-1) + 1e-6).sqrt()
        pooled = torch.cat([mean, std], dim=1)
        if self.training and pooled.size(0) == 1:
            style = self.project(pooled)
        else:
            style = self.emb_norm(self.project(self.pool_norm(pooled)))
        embedding = F.normalize(style, dim=1)
        logits = F.linear(embedding, F.normalize(self.classifier.weight, dim=1))
        if labels is not None:
            logits = logits - self.margin * F.one_hot(labels, logits.size(1)).to(logits)
        return embedding, self.scale * logits, self.moments(embedding)


def _tensor(x):
    return torch.as_tensor(x).detach().float().cpu()


def writer_cosine_sim(gen_emb, ref_emb):
    """Mean cosine for matching pairs, or for one pair of vectors."""
    return float(F.cosine_similarity(_tensor(gen_emb), _tensor(ref_emb), dim=-1).mean())


def _gallery(gen_embs, true_writer_ids, gallery_embs, gallery_writer_ids):
    """Average normalized shots per identity before ranking and verification."""
    queries = F.normalize(_tensor(gen_embs), dim=1)
    refs = F.normalize(_tensor(gallery_embs), dim=1)
    ids, index = np.unique(np.asarray(gallery_writer_ids), return_inverse=True)
    if (
        not len(queries)
        or not len(ids)
        or len(refs) != len(index)
        or len(queries) != len(true_writer_ids)
    ):
        raise ValueError("expected nonempty queries and gallery with one writer ID per row")
    centroids = torch.zeros(len(ids), refs.size(1)).index_add_(0, torch.as_tensor(index), refs)
    scores = (queries @ F.normalize(centroids, dim=1).T).numpy()
    matches = np.asarray(true_writer_ids)[:, None] == ids[None, :]
    return scores, matches


def ranked_hits(gen_embs, true_writer_ids, gallery_embs, gallery_writer_ids):
    scores, matches = _gallery(gen_embs, true_writer_ids, gallery_embs, gallery_writer_ids)
    ranking = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(matches, ranking, axis=1)


def writer_top1_top5(gen_embs, true_writer_ids, gallery_embs, gallery_writer_ids):
    hits = ranked_hits(gen_embs, true_writer_ids, gallery_embs, gallery_writer_ids)
    return float(hits[:, 0].mean()), float(hits[:, :5].any(1).mean())


def writer_verification_eer(gen_embs, true_writer_ids, gallery_embs, gallery_writer_ids):
    """Linearly interpolate the ROC crossing, grouping tied scores."""
    scores, matches = _gallery(gen_embs, true_writer_ids, gallery_embs, gallery_writer_ids)
    if matches.all() or not matches.any():
        raise ValueError("EER requires both genuine and impostor trials")
    fpr, tpr, _ = roc_curve(matches.ravel(), scores.ravel())
    return float(np.interp(0, fpr + tpr - 1, fpr))
