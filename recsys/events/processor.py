"""Applies interaction events to online user profiles (runs in the worker)."""

from __future__ import annotations

import logging
from typing import Any

from recsys.cache import VERSION_TTL_SECONDS, Cache, version_key
from recsys.domain import HIGH_SIGNAL_EVENTS, EventType, UserProfile
from recsys.store.catalog import Catalog
from recsys.store.profiles import MAX_RECENT, ProfileStore

log = logging.getLogger(__name__)

# affinity deltas per event type, spread over the item's genres
VIEW_AFFINITY = 1.0
CLICK_AFFINITY = 0.5
SKIP_AFFINITY = -1.0


class EventProcessor:
    def __init__(
        self,
        catalog: Catalog,
        profiles: ProfileStore,
        cache: Cache,
        *,
        global_mean_rating: float = 3.5,
        positive_threshold: float = 4.0,
        dedupe_ttl_seconds: int = 24 * 3600,
        max_items_per_user: int = 2000,
    ):
        self.catalog = catalog
        self.profiles = profiles
        self.cache = cache
        self.global_mean = global_mean_rating
        self.positive_threshold = positive_threshold
        self.dedupe_ttl = dedupe_ttl_seconds
        self.max_items = max_items_per_user
        self.processed = 0
        self.duplicates = 0

    async def handle(self, event: dict[str, Any]) -> None:
        # second line of idempotency: the queue is at-least-once
        key = f"processed:{event['user_id']}:{event['event_id']}"
        if not await self.cache.set_if_absent(key, self.dedupe_ttl):
            self.duplicates += 1
            return
        user_id = str(event["user_id"])
        movie_id = int(event["movie_id"])
        etype = EventType(event["event_type"])
        rating = event.get("rating")
        genres = self.catalog.meta(movie_id).genres if movie_id in self.catalog else ()

        def apply(p: UserProfile) -> None:
            # bound per-user state: past the cap, new titles still shape genre
            # affinity but are no longer recorded as seen/skipped
            room = len(p.seen) + len(p.skipped) < self.max_items

            def bump(delta: float) -> None:
                if not genres:
                    return
                share = delta / len(genres)
                for g in genres:
                    p.genre_affinity[g] = p.genre_affinity.get(g, 0.0) + share

            def add_positive() -> None:
                if movie_id in p.recent_positive:
                    p.recent_positive.remove(movie_id)
                p.recent_positive.append(movie_id)
                del p.recent_positive[:-MAX_RECENT]

            if etype is EventType.VIEW:
                if room:
                    p.seen.add(movie_id)
                add_positive()
                bump(VIEW_AFFINITY)
            elif etype is EventType.CLICK:
                bump(CLICK_AFFINITY)
            elif etype is EventType.SKIP:
                if room:
                    p.skipped.add(movie_id)
                bump(SKIP_AFFINITY)
            elif etype is EventType.RATING:
                if room:
                    p.seen.add(movie_id)
                r = float(rating)
                bump(r - self.global_mean)
                if r >= self.positive_threshold:
                    add_positive()
                elif movie_id in p.recent_positive:
                    p.recent_positive.remove(movie_id)

        await self.profiles.update(user_id, apply)
        if etype in HIGH_SIGNAL_EVENTS:
            await self.cache.incr(version_key(user_id), ttl=VERSION_TTL_SECONDS)
        self.processed += 1
