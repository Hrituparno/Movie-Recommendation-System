"""Async serving layer: cache, pipeline time budget, backpressure, fallback.

All CPU-bound work (candidate generation, ranking, diversity, cold start) runs
in a bounded thread pool so the event loop keeps serving other requests. The
whole compute path shares one time budget. When every worker is busy (for
example with requests that already blew their budget and are still finishing),
new requests skip the queue and get cached trending immediately.
"""

from __future__ import annotations

import asyncio
import logging
import threading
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
        workers = settings.pipeline_workers
        self.executor = executor or ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pipeline")
        # one slot per worker; a slot is released when the job really finishes,
        # not when the request stops waiting for it
        self._slots = threading.BoundedSemaphore(workers)

    async def warm_trending(self) -> None:
        """Publish per-genre trending lists to the cache for the fallback path."""
        for genre, ids in self.rec.trending.lists().items():
            key = trending_key(None if genre == ALL else genre)
            await self.cache.set_json(key, ids)
        # shared with the worker, which does not load the interaction log
        await self.cache.set_json("meta:global_mean", self.rec.index.global_mean)

    def free_slots(self) -> int:
        return self._slots._value  # noqa: SLF001 (read-only peek for the metrics gauge)

    async def profile(self, user_id: str) -> UserProfile:
        base = self.rec.index.base_profile(user_id)
        try:
            delta = await self.profiles.get(user_id)
        except Exception:
            # profile store (Redis) down: serve from the offline profile alone
            log.warning("profile store read failed for %s; using base profile", user_id)
            return base
        return base.merged_with(delta)

    async def _fallback(self, profile: UserProfile, limit: int, genre: str | None) -> list[ScoredItem]:
        canon = self.rec.catalog.canonical_genre(genre) if genre else None
        try:
            ids = await self.cache.get_json(trending_key(canon))
        except Exception:
            ids = None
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

        source: Source
        t1 = time.perf_counter()
        if not self._slots.acquire(blocking=False):
            lat["busy"] = True
            items = await self._fallback(profile, limit, genre)
            source = Source.FALLBACK_TRENDING
        else:
            fut = self.executor.submit(self.rec.recommend, profile, limit, genre)
            # released when the job ends or is cancelled before starting, never earlier
            fut.add_done_callback(lambda _f: self._slots.release())
            try:
                result = await asyncio.wait_for(
                    asyncio.wrap_future(fut), timeout=self.settings.pipeline_timeout_ms / 1000.0
                )
                items, source = result.items, result.source
                for name in ("candidate_ms", "rank_ms"):
                    if name in result.timings_ms:
                        lat[name] = result.timings_ms[name]
                if result.candidates is not None:
                    lat["candidates"] = result.candidates
            except TimeoutError:
                lat["timed_out"] = True
                lat["pipeline_ms"] = _ms(t1)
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
