"""Ranking metrics. `labels` are graded relevance (0-3) in ranked order."""
from __future__ import annotations

import math


def precision_at_k(labels: list[int], k: int, rel_threshold: int = 2) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(1 for x in labels[:k] if x >= rel_threshold) / k


def _dcg(labels: list[int], k: int) -> float:
    return sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(labels[:k]))


def ndcg_at_k(labels: list[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    ideal = _dcg(sorted(labels, reverse=True), k)
    return _dcg(labels, k) / ideal if ideal > 0 else 0.0
