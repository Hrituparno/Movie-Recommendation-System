"""Standalone background worker: consumes the Redis event stream and updates
online user profiles + cache invalidation.

    python -m recsys.events.worker
"""

from __future__ import annotations

import asyncio
import logging
import signal

from redis.asyncio import Redis

from recsys.cache import RedisCache
from recsys.config import Settings
from recsys.events.processor import EventProcessor
from recsys.events.queue import RedisStreamQueue
from recsys.store.catalog import Catalog
from recsys.store.profiles import RedisProfileStore

log = logging.getLogger("recsys.worker")


async def run(settings: Settings, stop: asyncio.Event | None = None) -> None:
    if not settings.redis_url:
        raise SystemExit("RECSYS_REDIS_URL is required for the standalone worker")
    stop = stop or asyncio.Event()
    redis = Redis.from_url(settings.redis_url)
    cache = RedisCache(redis)
    catalog = Catalog.from_csv(settings.movies_path)
    mean = await cache.get_json("meta:global_mean")
    processor = EventProcessor(
        catalog,
        RedisProfileStore(redis),
        cache,
        global_mean_rating=float(mean) if mean is not None else 3.5,
        positive_threshold=settings.positive_rating_threshold,
        dedupe_ttl_seconds=settings.idempotency_ttl_seconds,
        max_items_per_user=settings.max_items_per_user,
    )
    queue = RedisStreamQueue(
        redis, settings.events_stream, settings.events_group, maxlen=settings.events_stream_maxlen
    )
    log.info("worker consuming %s as %s/%s", settings.events_stream, settings.events_group, queue.consumer)
    try:
        await queue.consume(processor.handle, stop)
    finally:
        await redis.aclose()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    stop = asyncio.Event()

    async def _main() -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
        await run(Settings.from_env(), stop)

    asyncio.run(_main())


if __name__ == "__main__":
    main()
