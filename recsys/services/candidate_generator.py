"""Stage 1 — candidate generation.

Retrieves ``pool_size`` (default 100) candidates from three routes:

* **co-occurrence**: weighted sum of the user's recent positive items' top-K
  cosine neighbours (precomputed sparse matrix), with a position-based recency
  weight. Computed sparsely: only items that are someone's neighbour are touched.
* **content**: dot product between the user's content profile (mean embedding
  of recent positives) and the embeddings of *active* items (those with at
  least one interaction). Restricting to active items keeps never-watched
  catalogue filler out of personalised lists and cuts the work ~6x on
  MovieLens-small.
* **cold items**: newly added titles with zero interactions, matched by
  content similarity into a few reserved slots so they are not dropped.

Already-seen and skipped titles are excluded before selection.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from recsys.domain import Candidate, UserProfile
from recsys.store.catalog import Catalog
from recsys.store.interactions import InteractionIndex

SEED_DECAY = 0.9
COLD_ITEM_SLOTS = 5
COLD_ITEM_MIN_SIM = 0.3


def _top(rows: np.ndarray, score: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k (rows, scores) by score, descending, ignoring non-positive scores."""
    keep = score > 0
    rows, score = rows[keep], score[keep]
    if k <= 0:
        return rows[:0], score[:0]
    if len(rows) > k:
        part = np.argpartition(-score, k - 1)[:k]
        rows, score = rows[part], score[part]
    order = np.argsort(-score, kind="stable")
    return rows[order], score[order]


class CandidateGenerator:
    def __init__(
        self,
        catalog: Catalog,
        index: InteractionIndex,
        *,
        pool_size: int = 100,
        content_share: float = 0.3,
        history_seed_items: int = 30,
    ):
        self.catalog = catalog
        self.index = index
        self.pool_size = pool_size
        self.content_share = content_share
        self.history_seed_items = history_seed_items

    def _seed_rows(self, profile: UserProfile) -> tuple[list[int], np.ndarray]:
        seeds = [m for m in profile.recent_positive[-self.history_seed_items :] if m in self.catalog]
        rows = [self.catalog.index[m] for m in seeds]
        # newest seed weight 1.0, older ones decay geometrically
        w = SEED_DECAY ** np.arange(len(rows) - 1, -1, -1, dtype=np.float32)
        return rows, w

    def _allowed(self, rows: np.ndarray, excluded: np.ndarray, genre_col: int | None) -> np.ndarray:
        mask = ~np.isin(rows, excluded)
        if genre_col is not None:
            mask &= self.catalog.genre_matrix[rows, genre_col] > 0
        return mask

    def generate(
        self, profile: UserProfile, genre: str | None = None, k: int | None = None
    ) -> list[Candidate]:
        k = k or self.pool_size
        cat, idx = self.catalog, self.index
        idx.ensure_size(len(cat))
        seed_rows, w = self._seed_rows(profile)
        if not seed_rows:
            return []

        excluded = np.fromiter(
            (cat.index[m] for m in (profile.seen | profile.skipped) if m in cat.index), dtype=np.int64
        )
        genre_col: int | None = None
        if genre:
            canon = cat.canonical_genre(genre)
            if canon is None:
                return []
            genre_col = cat.genre_list.index(canon)

        user_vec = cat.content_profile(seed_rows, list(w))
        chosen: dict[int, str] = {}

        # 1) cold items: newly added titles with zero interactions
        if cat.new_movie_ids:
            new_rows = np.array([cat.index[m] for m in cat.new_movie_ids if m in cat.index], dtype=np.int64)
            new_rows = new_rows[idx.popularity[new_rows] == 0]
            new_rows = new_rows[self._allowed(new_rows, excluded, genre_col)]
            if len(new_rows):
                sim = cat.embeddings[new_rows] @ user_vec
                sim = np.where(sim >= COLD_ITEM_MIN_SIM, sim, 0.0)
                for r in _top(new_rows, sim, COLD_ITEM_SLOTS)[0]:
                    chosen[int(r)] = "cold_item"

        # 2) collaborative route, sparse: only neighbours of the seeds are touched
        co_vec = (sparse.csr_matrix(w[None, :]) @ idx.neighbours[seed_rows]).tocsr()
        co_rows = co_vec.indices.astype(np.int64)
        co_vals = co_vec.data.astype(np.float32)
        if len(co_vals) and co_vals.max() > 0:
            co_vals = co_vals / co_vals.max()
        keep = self._allowed(co_rows, excluded, genre_col)
        co_rows, co_vals = co_rows[keep], co_vals[keep]
        n_content = int(round(k * self.content_share))
        for r in _top(co_rows, co_vals, k - n_content - len(chosen))[0]:
            chosen.setdefault(int(r), "cooccurrence")

        # 3) content route over active items, tie-broken by popularity
        active = idx.active_rows
        active = active[self._allowed(active, excluded, genre_col)]
        if chosen:
            active = active[~np.isin(active, np.fromiter(chosen, dtype=np.int64))]
        if len(active):
            content = cat.embeddings[active] @ user_vec
            pop = idx.popularity[active]
            pmax = float(idx.popularity.max()) or 1.0
            content_rank = content * (0.85 + 0.15 * np.log1p(pop) / np.log1p(pmax))
            for r in _top(active, content_rank, k - len(chosen))[0]:
                chosen.setdefault(int(r), "content")

        if not chosen:
            return []
        rows = np.fromiter(chosen, dtype=np.int64)
        co_lookup = dict(zip(co_rows.tolist(), co_vals.tolist(), strict=True))
        co_score = np.array([co_lookup.get(int(r), 0.0) for r in rows], dtype=np.float32)
        content_score = np.clip(cat.embeddings[rows] @ user_vec, 0.0, 1.0)
        sim = 0.7 * co_score + 0.3 * content_score
        cold = np.array([chosen[int(r)] == "cold_item" for r in rows])
        sim = np.where(cold, np.maximum(sim, content_score * 0.8), sim)
        return [
            Candidate(int(cat.movie_ids[r]), float(s), chosen[int(r)]) for r, s in zip(rows, sim, strict=True)
        ]
