"""Stage 1 — candidate generation.

Retrieves ``pool_size`` (default 100) candidates from two routes:

* **co-occurrence**: sum of the user's recent positive items' top-K cosine
  neighbours (precomputed sparse matrix), with a position-based recency weight;
* **content**: dot product between the user's content profile (mean embedding
  of recent positives) and every catalog item. This route is what lets
  zero-interaction titles surface (cold items).

Already-seen and skipped titles are excluded before selection.
"""

from __future__ import annotations

import numpy as np

from recsys.domain import Candidate, UserProfile
from recsys.store.catalog import Catalog
from recsys.store.interactions import InteractionIndex

SEED_DECAY = 0.9
COLD_ITEM_SLOTS = 5
COLD_ITEM_MIN_SIM = 0.3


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

    def scores(self, profile: UserProfile) -> tuple[np.ndarray, np.ndarray]:
        """Dense (cooccurrence, content) score arrays over the whole catalog."""
        self.index.ensure_size(len(self.catalog))
        rows, w = self._seed_rows(profile)
        n = len(self.catalog)
        if not rows:
            return np.zeros(n, np.float32), np.zeros(n, np.float32)
        nb = self.index.neighbours[rows]
        co = np.asarray(nb.T @ w).ravel().astype(np.float32)
        mx = co.max()
        if mx > 0:
            co /= mx
        content = self.catalog.embeddings @ self.catalog.content_profile(rows, list(w))
        return co, content.astype(np.float32)

    def generate(
        self, profile: UserProfile, genre: str | None = None, k: int | None = None
    ) -> list[Candidate]:
        k = k or self.pool_size
        cat = self.catalog
        co, content = self.scores(profile)
        n = len(cat)
        allowed = np.ones(n, dtype=bool)
        excl = [cat.index[m] for m in (profile.seen | profile.skipped) if m in cat.index]
        allowed[excl] = False
        if genre:
            allowed &= cat.genre_mask(genre)

        chosen: dict[int, str] = {}

        def take(score: np.ndarray, want: int, route: str, extra_mask: np.ndarray | None = None) -> None:
            mask = allowed & (score > 0)
            if extra_mask is not None:
                mask &= extra_mask
            if chosen:
                mask[list(chosen)] = False
            avail = int(mask.sum())
            want = min(want, avail)
            if want <= 0:
                return
            s = np.where(mask, score, -np.inf)
            top = np.argpartition(-s, want - 1)[:want]
            for r in top[np.argsort(-s[top], kind="stable")]:
                chosen[int(r)] = route

        # 1) cold items: newly added titles with zero interactions, content-similar
        if cat.new_movie_ids:
            new_mask = np.zeros(n, dtype=bool)
            new_mask[[cat.index[m] for m in cat.new_movie_ids if m in cat.index]] = True
            new_mask &= self.index.popularity[:n] == 0
            take(np.where(content >= COLD_ITEM_MIN_SIM, content, 0.0), COLD_ITEM_SLOTS, "cold_item", new_mask)

        # 2) collaborative route
        n_content = int(round(k * self.content_share))
        take(co, k - n_content - len(chosen), "cooccurrence")

        # 3) content route, tie-broken by popularity so identical genre vectors
        #    don't return arbitrary obscure titles
        pop = self.index.popularity[:n]
        pop_norm = np.log1p(pop) / np.log1p(pop.max()) if pop.max() > 0 else pop
        take(content * (0.9 + 0.1 * pop_norm), k - len(chosen), "content")

        rows = np.fromiter(chosen.keys(), dtype=np.int64)
        if len(rows) == 0:
            return []
        sim = 0.7 * co[rows] + 0.3 * content[rows]
        cold = np.array([chosen[int(r)] == "cold_item" for r in rows])
        sim = np.where(cold, np.maximum(sim, content[rows] * 0.8), sim)
        return [Candidate(int(cat.movie_ids[r]), float(s), chosen[int(r)]) for r, s in zip(rows, sim)]
