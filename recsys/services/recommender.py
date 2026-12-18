"""Synchronous pipeline: profile -> candidates -> rank -> diversify.

This is the pure, I/O-free core, shared by the API (which adds caching,
timeouts and fallback around it) and by the offline evaluation script.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from recsys.config import Settings
from recsys.domain import Candidate, ScoredItem, Source, UserProfile
from recsys.services.candidate_generator import CandidateGenerator
from recsys.services.diversity import enforce_no_consecutive, mmr_rerank
from recsys.services.ranker import Ranker
from recsys.services.trending import TrendingService
from recsys.store.catalog import Catalog
from recsys.store.interactions import InteractionIndex


@dataclass
class PipelineResult:
    items: list[ScoredItem]
    source: Source
    timings_ms: dict[str, float] = field(default_factory=dict)
    candidates: int | None = None


class Recommender:
    def __init__(self, catalog: Catalog, index: InteractionIndex, settings: Settings):
        self.catalog = catalog
        self.index = index
        self.settings = settings
        self.data_source = "custom"
        self.trending = TrendingService(catalog, index)
        self.candidates = CandidateGenerator(
            catalog,
            index,
            pool_size=settings.candidate_pool_size,
            content_share=settings.content_candidate_share,
            als_share=settings.als_candidate_share,
            history_seed_items=settings.history_seed_items,
            sim_mix=(settings.sim_mix_cooccurrence, settings.sim_mix_als, settings.sim_mix_content),
        )
        self.ranker = Ranker(catalog, index, settings.weights, settings.recency_half_life_years)

    # -- building blocks (used separately by the async serving layer) ------
    @staticmethod
    def is_cold_start(profile: UserProfile) -> bool:
        return not profile.recent_positive

    def cold_start(self, profile: UserProfile, limit: int, genre: str | None) -> list[ScoredItem]:
        pool = self.trending.cold_start(profile, limit * 3, genre, self.settings.cold_start_genre_weight)
        # same franchise rules as the personalised path (no back-to-back, <= N per series)
        return mmr_rerank(
            pool,
            self.catalog,
            k=limit,
            lambda_=0.95,
            max_per_franchise=self.settings.max_per_franchise,
        )

    def generate_candidates(self, profile: UserProfile, genre: str | None) -> list[Candidate]:
        return self.candidates.generate(profile, genre=genre)

    def rank(self, profile: UserProfile, cands: list[Candidate], limit: int) -> list[ScoredItem]:
        scored = self.ranker.score(profile, cands)
        return mmr_rerank(
            scored,
            self.catalog,
            k=limit,
            lambda_=self.settings.mmr_lambda,
            max_per_franchise=self.settings.max_per_franchise,
        )

    # -- full pipeline -----------------------------------------------------
    def recommend(self, profile: UserProfile, limit: int = 10, genre: str | None = None) -> PipelineResult:
        t0 = time.perf_counter()
        if self.is_cold_start(profile):
            items = self.cold_start(profile, limit, genre)
            return PipelineResult(items, Source.COLD_START, {"total_ms": _ms(t0)})
        cands = self.generate_candidates(profile, genre)
        t1 = time.perf_counter()
        items = self.rank(profile, cands, limit)
        t2 = time.perf_counter()
        if len(items) < limit:  # top up thin genre-filtered results
            have = {i.movie_id for i in items} | profile.seen | profile.skipped
            for m in self.trending.top(genre, have, limit - len(items)):
                items.append(ScoredItem(m, 0.0, {"trending_fill": 1.0}))
            items = enforce_no_consecutive(items, self.catalog)
        return PipelineResult(
            items,
            Source.PERSONALIZED,
            {"candidate_ms": _ms(t0, t1), "rank_ms": _ms(t1, t2), "total_ms": _ms(t0)},
            candidates=len(cands),
        )


def _ms(start: float, end: float | None = None) -> float:
    return round(((end or time.perf_counter()) - start) * 1000, 3)
