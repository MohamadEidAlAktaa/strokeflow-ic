"""Deterministic character and ligature coverage under an ICL token budget."""

from collections import Counter
from math import fsum

import numpy as np


def _features(text):
    unigrams = {char for char in text if not char.isspace()}
    bigrams = {a + b for a, b in zip(text, text[1:]) if not (a + b).isspace()}
    return unigrams | bigrams


def _token_count(candidate, text):
    if hasattr(candidate, "pen"):
        return len(candidate.pen)
    if hasattr(candidate, "points"):
        return len(candidate.points)
    return max(1, 10 * len(text))


def _normalize_styles(embeddings, count):
    styles = np.asarray(embeddings, dtype=float)
    if styles.ndim != 2 or len(styles) != count or not np.isfinite(styles).all():
        raise ValueError("expected one finite style embedding per candidate")
    norms = np.linalg.norm(styles, axis=1, keepdims=True)
    return styles / np.where(norms > 0, norms, 1)


def select_char_rag_refs(
    candidates,
    target_text: str,
    *,
    max_tokens: int = 1024,
    max_refs: int = 15,
    style_embeddings: np.ndarray | None = None,
    text_fn=None,
    token_len_fn=None,
    allow_overflow: bool = False,
) -> list[int]:
    """Cover rare target features first, then fill remaining slots by diversity.

    With no coverage or style anchor, the first affordable index seeds diversity.
    Overflow can only supply a single shortest reference when none fit.
    """
    if not len(candidates) or max_refs <= 0:
        return []
    texts, tokens = [], []
    for candidate in candidates:
        if text_fn is None:
            text = candidate if isinstance(candidate, str) else candidate.text
        else:
            text = text_fn(candidate)
        texts.append(text)
        cost = _token_count(candidate, text) if token_len_fn is None else token_len_fn(candidate)
        if cost < 0:
            raise ValueError("token lengths must be nonnegative")
        tokens.append(cost)

    available = [i for i, cost in enumerate(tokens) if cost <= max_tokens]
    if not available:
        return [int(np.argmin(tokens))] if allow_overflow else []

    uncovered = _features(target_text)
    features = [_features(text) & uncovered for text in texts]
    frequency = Counter(f for doc in features for f in doc)
    weights = {f: (1.5 if len(f) == 2 else 1.0) / (1 + n) for f, n in frequency.items()}
    styles = None if style_embeddings is None else _normalize_styles(style_embeddings, len(texts))
    signatures = [(len(text), text[:1]) for text in texts]
    selected = []

    def coverage_score(i):
        gain = fsum(weights[f] for f in features[i] & uncovered)
        return gain, gain / max(1, tokens[i]), -i

    def diversity_score(i):
        if not selected:
            return (0, -i)
        if styles is not None:
            return min(1 - styles[i] @ styles[j] for j in selected), -i
        novel = all(signatures[i] != signatures[j] for j in selected)
        spread = min(abs(len(texts[i]) - len(texts[j])) for j in selected)
        return novel, spread, -i

    remaining = max_tokens
    while available and len(selected) < max_refs:
        best = max(available, key=coverage_score) if uncovered else None
        if best is None or uncovered.isdisjoint(features[best]):
            # The budget only shrinks, so coverage cannot improve later.
            uncovered.clear()
            best = max(available, key=diversity_score)
        else:
            uncovered.difference_update(features[best])
        selected.append(best)
        remaining -= tokens[best]
        available = [i for i in available if i != best and tokens[i] <= remaining]

    return selected
