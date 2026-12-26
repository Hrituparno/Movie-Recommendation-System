"""Wires infrastructure (Redis or in-memory) to the services."""

from __future__ import annotations

from dataclasses import dataclass, field

from redis.asyncio import Redis

from recsys.cache import Cache, MemoryCache, RedisCache
from recsys.config import Settings
from recsys.data.loader import load_links, load_tmdb, load_wikidata_trailers
from recsys.events.processor import EventProcessor
from recsys.events.queue import EventQueue, InProcessQueue, RedisStreamQueue
from recsys.services.recommender import Recommender
from recsys.services.serving import RecommendationService
from recsys.services.trailers import TrailerService
from recsys.store.profiles import MemoryProfileStore, ProfileStore, RedisProfileStore


@dataclass
class Container:
    settings: Settings
    recommender: Recommender
    cache: Cache
    profiles: ProfileStore
    queue: EventQueue
    processor: EventProcessor
    service: RecommendationService
    trailers: TrailerService
    redis: Redis | None = None
    overviews: dict[int, str] = field(default_factory=dict)  # TMDB plot summaries

    async def close(self) -> None:
        self.service.executor.shutdown(wait=False, cancel_futures=True)
        if self.redis is not None:
            try:
                await self.redis.aclose()
            except Exception:  # already broken connection
                pass


def build_container(settings: Settings, recommender: Recommender, redis: Redis | None = None) -> Container:
    """``redis`` may be injected (e.g. fakeredis in tests); otherwise one is
    created from ``settings.redis_url`` if set, else everything is in-memory."""
    if redis is None and settings.redis_url:
        redis = Redis.from_url(settings.redis_url, socket_timeout=2.0, socket_connect_timeout=2.0)
    cache: Cache
    profiles: ProfileStore
    queue: EventQueue
    if redis is not None:
        cache = RedisCache(redis)
        profiles = RedisProfileStore(redis)
        queue = RedisStreamQueue(
            redis, settings.events_stream, settings.events_group, maxlen=settings.events_stream_maxlen
        )
    else:
        cache = MemoryCache()
        profiles = MemoryProfileStore(settings.max_profiles)
        queue = InProcessQueue()
    processor = EventProcessor(
        recommender.catalog,
        profiles,
        cache,
        global_mean_rating=recommender.index.global_mean,
        positive_threshold=settings.positive_rating_threshold,
        dedupe_ttl_seconds=settings.idempotency_ttl_seconds,
        max_items_per_user=settings.max_items_per_user,
    )
    service = RecommendationService(recommender, cache, profiles, settings)
    tmdb = load_tmdb(settings.tmdb_path)
    prefetched = {
        int(r.movieId): (r.youtube_key, r.poster_path)
        for r in tmdb.itertuples(index=False)
        if r.youtube_key or r.poster_path
    }
    trailers = TrailerService(
        recommender.catalog,
        load_links(settings.links_path),
        settings.tmdb_api_key,
        prefetched=prefetched,
        wikidata=load_wikidata_trailers(settings.wikidata_path) if settings.wikidata_trailers else {},
        proxy_posters=settings.proxy_posters,
    )
    overviews = {int(r.movieId): r.overview for r in tmdb.itertuples(index=False) if r.overview}
    return Container(
        settings, recommender, cache, profiles, queue, processor, service, trailers, redis, overviews
    )
