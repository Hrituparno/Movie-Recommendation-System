"""Diversity re-ranking: Maximal Marginal Relevance with hard franchise rules.

Rules, applied greedily:
  1. never place two items of the same franchise back to back;
  2. at most ``max_per_franchise`` items per franchise in the list;
  3. titles in the same TMDB collection (when TMDB data is present) are one
     franchise; near-duplicate titles count as the same franchise even when the
     franchise heuristic missed them: title TF-IDF cosine >= ``DUP_THRESHOLD``, or one
     multi-word franchise key prefixing another ("toy story" / "toy story of terror").
Among items that satisfy the rules, pick argmax of
  lambda * relevance - (1 - lambda) * max_similarity_to_already_selected
where similarity = max(content cosine, title cosine).
If the rules leave nothing to pick, rule 2 is relaxed (rule 1 never is).
"""

from __future__ import annotations

import numpy as np

from recsys.domain import ScoredItem
from recsys.store.catalog import Catalog

DUP_THRESHOLD = 0.6


def _franchise_groups(catalog: Catalog, rows: np.ndarray, title_sim: np.ndarray) -> list[int]:
    """Union-find over franchise key equality and title near-duplicates."""
    n = len(rows)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    keys: dict[str, int] = {}
    for i, r in enumerate(rows):
        k = str(catalog.franchises[r])
        if k:
            if k in keys:
                union(keys[k], i)
            else:
                keys[k] = i
    # "toy story" vs "toy story of terror": a multi-word key that prefixes another.
    # Look up each key's multi-word prefixes instead of comparing all pairs.
    for key, i in keys.items():
        words = key.split()
        for n_words in range(2, len(words)):
            j = keys.get(" ".join(words[:n_words]))
            if j is not None:
                union(j, i)
    # same TMDB collection (e.g. Batman Begins / The Dark Knight), when known
    by_collection: dict[int, int] = {}
    for i, r in enumerate(rows):
        col = int(catalog.collections[r]) if hasattr(catalog, "collections") else -1
        if col >= 0:
            if col in by_collection:
                union(by_collection[col], i)
            else:
                by_collection[col] = i
    a, b = np.nonzero(np.triu(title_sim >= DUP_THRESHOLD, k=1))
    for i, j in zip(a, b):
        union(int(i), int(j))
    return [find(i) for i in range(n)]


def mmr_rerank(
    items: list[ScoredItem],
    catalog: Catalog,
    k: int,
    lambda_: float = 0.75,
    max_per_franchise: int = 2,
) -> list[ScoredItem]:
    if not items:
        return []
    rows = np.array([catalog.index[it.movie_id] for it in items], dtype=np.int64)
    rel = np.array([it.score for it in items], dtype=np.float64)
    span = rel.max() - rel.min()
    rel = (rel - rel.min()) / span if span > 0 else np.ones_like(rel)

    emb = catalog.embeddings[rows]
    content_sim = emb @ emb.T
    t = catalog.title_tfidf[rows]
    title_sim = (t @ t.T).toarray()
    sim = np.maximum(content_sim, title_sim)
    groups = _franchise_groups(catalog, rows, title_sim)

    n = len(items)
    group_ids = np.unique(np.asarray(groups), return_inverse=True)[1]
    per_group = np.zeros(group_ids.max() + 1, dtype=np.int64)
    available = np.ones(n, dtype=bool)
    max_sim = np.zeros(n)
    selected: list[int] = []

    while available.any() and len(selected) < k:
        value = lambda_ * rel - (1 - lambda_) * max_sim
        not_after_same = available.copy()
        if selected:
            not_after_same &= group_ids != group_ids[selected[-1]]
        strict = not_after_same & (per_group[group_ids] < max_per_franchise)
        # rule 2 (cap) relaxes only when nothing else fits; rule 1 never does
        pool = strict if strict.any() else not_after_same
        if not pool.any():  # only same-franchise items remain right after one another
            break
        pick = int(np.argmax(np.where(pool, value, -np.inf)))
        selected.append(pick)
        available[pick] = False
        per_group[group_ids[pick]] += 1
        np.maximum(max_sim, sim[pick], out=max_sim)

    out = []
    for pos, i in enumerate(selected):
        it = items[i]
        bd = dict(it.breakdown)
        bd["mmr_penalty"] = round(float(np.max(sim[i, selected[:pos]])) if pos else 0.0, 4)
        out.append(ScoredItem(movie_id=it.movie_id, score=it.score, breakdown=bd, because=it.because))
    return out


def enforce_no_consecutive(items: list[ScoredItem], catalog: Catalog) -> list[ScoredItem]:
    """Final guard for lists not produced by ``mmr_rerank`` (cold-start,
    trending top-ups): pull the next different-franchise item forward when two
    neighbours share a franchise; drop the item if no such item exists."""
    out: list[ScoredItem] = []
    pool = list(items)
    while pool:
        prev = str(catalog.franchises[catalog.index[out[-1].movie_id]]) if out else None
        for j, it in enumerate(pool):
            key = str(catalog.franchises[catalog.index[it.movie_id]])
            if not prev or not key or key != prev:
                out.append(pool.pop(j))
                break
        else:
            break
    return out
