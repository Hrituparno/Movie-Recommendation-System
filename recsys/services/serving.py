"""Async serving layer: cache, ranker timeout budget, graceful fallback."""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from recsys.cache import Cache, rec_key, trending_key, version_key
from recsys.config import Settings
from recsys.domain import ScoredItem, Source, UserProfile
from recsys.services.diversity import enforce_no_consecutive
from recsys.services.recommender import Recommender
from recsys.services.trending import ALL
from recsys.store.profiles import ProfileStore

log = logging.getLogger(__name__)


@dataclass
class Served:
    user_id: str
    source: Source
    items: list[ScoredItem]
    latency: dict[str, Any]


class RecommendationService:
    def __init__(
        self,
        recommender: Recommender,
        cache: Cache,
        profiles: ProfileStore,
        settings: Settings,
        executor: ThreadPoolExecutor | None = None,
    ):
        self.rec = recommender
        self.cache = cache
        self.profiles = profiles
        self.settings = settings
        self.executor = executor or ThreadPoolExecutor(max_workers=4, thread_name_prefix="ranker")

    async def warm_trending(self) -> None:
        """Publish per-genre trending lists to the cache for the fallback path."""
        for genre, ids in self.rec.trending.lists().items():
            key = trending_key(None if genre == ALL else genre)
            await self.cache.set_json(key, ids)
        # shared with the worker, which does not load the interaction log
        await self.cache.set_json("meta:global_mean", self.rec.index.global_mean)

    async def profile(self, user_id: str) -> UserProfile:
        base = self.rec.index.base_profile(user_id)
        delta = await self.profiles.get(user_id)
        return base.merged_with(delta)

    async def _fallback(self, profile: UserProfile, limit: int, genre: str | None) -> list[ScoredItem]:
        canon = self.rec.catalog.canonical_genre(genre) if genre else None
        ids = await self.cache.get_json(trending_key(canon))
        if ids is None:  # cache unavailable or cold: compute locally
            ids = self.rec.trending.top(canon, set(), 200)
        excl = profile.seen | profile.skipped
        picked = [m for m in ids if m not in excl and m in self.rec.catalog][: limit * 2]
        items = [ScoredItem(m, 0.0, {"trending_rank": float(i + 1)}) for i, m in enumerate(picked)]
        return enforce_no_consecutive(items, self.rec.catalog)[:limit]

    async def recommend(self, user_id: str, limit: int, genre: str | None) -> Served:
        t0 = time.perf_counter()
        lat: dict[str, Any] = {"cache_hit": False}
        profile = await self.profile(user_id)
        try:
            version = await self.cache.get_int(version_key(user_id))
            key = rec_key(user_id, version, genre, limit)
            cached = await self.cache.get_json(key)
        except Exception:
            log.exception("cache read failed")
            key, cached = None, None

        if cached is not None:
            excl = profile.seen | profile.skipped
            items = [ScoredItem(**d) for d in cached["items"] if d["movie_id"] not in excl]
            lat.update(cache_hit=True, total_ms=_ms(t0))
            return Served(user_id, Source(cached["source"]), items, lat)

        loop = asyncio.get_running_loop()
        source: Source
        t2 = time.perf_counter()
        try:
            if self.rec.is_cold_start(profile):
                items = self.rec.cold_start(profile, limit, genre)
                source = Source.COLD_START
            else:
                t1 = time.perf_counter()
                cands = self.rec.generate_candidates(profile, genre)
                lat["candidate_ms"] = _ms(t1)
                lat["candidates"] = len(cands)
                t2 = time.perf_counter()
                fut = loop.run_in_executor(self.executor, self.rec.rank, profile, cands, limit)
                items = await asyncio.wait_for(fut, timeout=self.settings.ranker_timeout_ms / 1000.0)
                lat["rank_ms"] = _ms(t2)
                source = Source.PERSONALIZED
                if len(items) < limit:
                    have = {i.movie_id for i in items} | profile.seen | profile.skipped
                    for m in self.rec.trending.top(genre, have, limit - len(items)):
                        items.append(ScoredItem(m, 0.0, {"trending_fill": 1.0}))
                    items = enforce_no_consecutive(items, self.rec.catalog)
        except TimeoutError:
            lat["timed_out"] = True
            lat["rank_ms"] = _ms(t2)
            items = await self._fallback(profile, limit, genre)
            source = Source.FALLBACK_TRENDING
        except Exception as exc:  # never 500 on the read path
            log.exception("recommendation pipeline failed")
            lat["error"] = type(exc).__name__
            items = await self._fallback(profile, limit, genre)
            source = Source.FALLBACK_TRENDING

        if key is not None and source is not Source.FALLBACK_TRENDING:
            try:
                await self.cache.set_json(
                    key,
                    {"source": source.value, "items": [i.__dict__ for i in items]},
                    ttl=self.settings.cache_ttl_seconds,
                )
            except Exception:
                log.exception("cache write failed")
        lat["total_ms"] = _ms(t0)
        return Served(user_id, source, items, lat)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)
