"""Seeded, non-mutating augmentations for reference/target training pairs."""

from dataclasses import replace
from math import ceil

import numpy as np

from ..schema import stroke_slices
from .cache import CachedStroke


class PairConsistentAugmentor:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def __call__(self, ref_samples, target_sample):
        shear = np.tan(np.deg2rad(self.rng.uniform(-10, 10)))
        aspect = self.rng.uniform(0.9, 1.1)
        scale = self.rng.uniform(0.9, 1.1)
        matrix = scale * np.array([[aspect, shear], [0, 1]])

        def transform(sample):
            points = sample.points.copy()
            points[:, :2] = np.einsum("ij,nj->ni", matrix, points[:, :2])
            return replace(sample, points=points)

        return [transform(s) for s in ref_samples], transform(target_sample)


class CharacterDropoutCurriculum:
    """Guarantee at least a fraction of *distinct* target codepoints unseen.

    Pass a new fraction per training step to schedule the difficulty. Remove
    every occurrence of selected characters, including ambiguous connectors.
    Without point alignment, discard the entire affected reference.
    """

    def __init__(self, fraction=0.3, seed=None):
        self.fraction = fraction
        self.rng = np.random.default_rng(seed)

    def __call__(self, ref_samples, target_sample, fraction=None):
        fraction = self.fraction if fraction is None else fraction
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be in [0, 1]")
        refs = list(ref_samples)
        target = set(target_sample.text)
        seen = target.intersection("".join(s.text for s in refs))
        n = max(0, ceil(fraction * len(target)) - len(target - seen))
        removed = set(self.rng.choice(sorted(seen), n, replace=False)) if n else set()
        result = []
        for s in refs:
            if removed.isdisjoint(s.text):
                result.append(s)
                continue
            if s.char_ids is None:
                continue
            keep = np.array([c not in removed for c in s.text])
            idx = np.flatnonzero((s.char_ids >= 0) & keep[s.char_ids])
            if not len(idx):
                continue
            text = "".join(c for c in s.text if c not in removed)
            ids = (keep.cumsum() - 1)[s.char_ids[idx]]
            if isinstance(s, CachedStroke):
                result.append(s.select_characters(idx, text, ids))
                continue
            points = s.points[idx]
            points[:, 0] -= points[0, 0]
            points[np.r_[np.diff(idx) != 1, True], 3] = 1
            times = None if s.timestamps is None else s.timestamps[idx]
            result.append(replace(s, text=text, points=points, char_ids=ids, timestamps=times))
        return result, target_sample


class DerenderingNoiseAugmentor:
    """Corrupt reference geometry only. Reversed paths lose their timing."""

    def __init__(
        self,
        p=0.3,
        seed=None,
        *,
        jitter=0.01,
        reverse_prob=0.2,
        merge_prob=0.1,
        missed_lift_prob=0.1,
    ):
        if not all(0 <= v <= 1 for v in (p, reverse_prob, merge_prob, missed_lift_prob)):
            raise ValueError("probabilities must be in [0, 1]")
        self.rng = np.random.default_rng(seed)
        self.p, self.jitter = p, jitter
        self.reverse_prob = reverse_prob
        self.merge_prob, self.missed_lift_prob = merge_prob, missed_lift_prob

    def _corrupt(self, sample):
        rng = self.rng
        if not len(sample.points) or rng.random() >= self.p:
            return sample
        points = sample.points.copy()
        ids = None if sample.char_ids is None else sample.char_ids.copy()
        times = sample.timestamps
        points[:, :2] += rng.normal(0, self.jitter, points[:, :2].shape)
        for span in stroke_slices(sample.points[:, 3]):
            if rng.random() < self.reverse_prob:
                points[span, :3] = points[span, :3][::-1]
                if ids is not None:
                    ids[span] = ids[span][::-1]
                times = None
        for i in np.flatnonzero(points[:-1, 3]):
            if rng.random() < self.merge_prob:
                points[i : i + 2, :2] = points[i : i + 2, :2].mean(axis=0)
                points[i, 3] = 0
            elif rng.random() < self.missed_lift_prob:
                points[i, 3] = 0
        points[:, 0] -= points[0, 0]
        return replace(sample, points=points, char_ids=ids, timestamps=times)

    def __call__(self, ref_samples, target_sample):
        return [self._corrupt(s) for s in ref_samples], target_sample
