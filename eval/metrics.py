"""Ranking metrics (binary relevance)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for m in recommended[:k] if m in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, m in enumerate(recommended[:k]) if m in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def catalog_coverage(lists: Iterable[Sequence[int]], catalog_size: int) -> float:
    seen: set[int] = set()
    for lst in lists:
        seen.update(lst)
    return len(seen) / catalog_size if catalog_size else 0.0


def consecutive_repeat_rate(lists: Iterable[Sequence[str]]) -> float:
    """Share of adjacent pairs that belong to the same franchise."""
    pairs = repeats = 0
    for keys in lists:
        for a, b in zip(keys, keys[1:]):
            pairs += 1
            repeats += int(bool(a) and a == b)
    return repeats / pairs if pairs else 0.0
