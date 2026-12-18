"""Time-decayed trending lists and the cold-start blend for new users."""

from __future__ import annotations

import numpy as np

from recsys.domain import Candidate, ScoredItem, UserProfile
from recsys.store.catalog import Catalog
from recsys.store.interactions import InteractionIndex

ALL = "__all__"


class TrendingService:
    def __init__(self, catalog: Catalog, index: InteractionIndex, list_size: int = 200):
        self.catalog = catalog
        self.index = index
        self.list_size = list_size
        self._lists: dict[str, list[int]] = {}
        self.refresh()

    def refresh(self) -> None:
        self.index.ensure_size(len(self.catalog))
        t = self.index.trending
        self._norm = (np.log1p(t) / np.log1p(t.max())).astype(np.float32) if t.max() > 0 else t
        lists: dict[str, list[int]] = {ALL: self._top(np.ones(len(t), dtype=bool))}
        for g in self.catalog.genre_list:
            lists[g] = self._top(self.catalog.genre_mask(g))
        self._lists = lists

    def _top(self, mask: np.ndarray) -> list[int]:
        scores = np.where(mask & (self.index.trending > 0), self.index.trending, -1.0)
        k = min(self.list_size, int((scores > 0).sum()))
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [int(self.catalog.movie_ids[r]) for r in top]

    def lists(self) -> dict[str, list[int]]:
        return self._lists

    def top(self, genre: str | None = None, exclude: set[int] | None = None, k: int = 10) -> list[int]:
        key = ALL if genre is None else (self.catalog.canonical_genre(genre) or ALL)
        exclude = exclude or set()
        return [m for m in self._lists.get(key, []) if m not in exclude][:k]

    def normalised(self) -> np.ndarray:
        return self._norm

    # ------------------------------------------------------------ cold start
    def cold_start(
        self,
        profile: UserProfile,
        limit: int,
        genre: str | None,
        genre_weight: float,
    ) -> list[ScoredItem]:
        """Blend onboarding genre preferences with time-decayed trending."""
        cat = self.catalog
        n = len(cat)
        prefs = [g for g in (profile.onboarding_genres or []) if cat.canonical_genre(g)]
        if genre and cat.canonical_genre(genre):
            prefs = prefs + [genre]
        if prefs:
            pv = cat.genre_vector({g: 1.0 for g in prefs})
            pv = (pv > 0).astype(np.float32)
            n_genres = cat.genre_matrix.sum(axis=1)
            overlap = cat.genre_matrix @ pv
            genre_match = np.divide(overlap, np.maximum(n_genres, 1.0))
            w = genre_weight
        else:
            genre_match = np.zeros(n, dtype=np.float32)
            w = 0.0
        trend = self._norm
        score = w * genre_match + (1 - w) * trend
        mask = trend > 0  # only titles with some recent activity
        if genre:
            mask &= cat.genre_mask(genre)
        excl = profile.seen | profile.skipped
        if excl:
            rows = [cat.index[m] for m in excl if m in cat.index]
            mask[rows] = False
        score = np.where(mask, score, -np.inf)
        k = min(limit, int(mask.sum()))
        if k == 0:
            return []
        top = np.argpartition(-score, k - 1)[:k]
        top = top[np.argsort(-score[top], kind="stable")]
        return [
            ScoredItem(
                movie_id=int(cat.movie_ids[r]),
                score=float(score[r]),
                breakdown={"genre_match": float(genre_match[r]), "trending": float(trend[r])},
            )
            for r in top
        ]

    def as_candidates(self, genre: str | None, exclude: set[int], k: int) -> list[Candidate]:
        ids = self.top(genre, exclude, k)
        norm = self._norm
        return [Candidate(m, float(norm[self.catalog.index[m]]), "trending") for m in ids]
