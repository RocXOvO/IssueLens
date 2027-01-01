"""Localization metrics and paired significance tests."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def accuracy_at(ranked: Sequence[str], gold: Sequence[str], k: int) -> float:
    """Return 1 if all gold locations are in the top k, the strict metric used by LocAgent and SweRank."""
    return float(set(gold) <= set(ranked[:k]))


def recall_at(ranked: Sequence[str], gold: Sequence[str], k: int) -> float:
    """Return the fraction of gold locations in the top k."""
    return len(set(gold) & set(ranked[:k])) / len(set(gold))


def reciprocal_rank(ranked: Sequence[str], gold: Sequence[str]) -> float:
    """Return 1 / rank of the first gold location, or 0."""
    return next((1.0 / rank for rank, item in enumerate(ranked, 1) if item in set(gold)), 0.0)


def paired_bootstrap(before: Sequence[float], after: Sequence[float], rounds: int = 10_000) -> tuple[float, float]:
    """Return the 95% confidence interval of the mean improvement, resampling cases."""
    difference = np.asarray(after) - np.asarray(before)
    picks = np.random.default_rng(0).integers(0, len(difference), size=(rounds, len(difference)))
    low, high = np.percentile(difference[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)
