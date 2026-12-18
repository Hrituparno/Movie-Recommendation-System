"""Online user-profile deltas, written by the event worker and read by the API.

The API merges ``base profile (offline index) + delta (this store)`` on every
request. With Redis the delta is shared between the API and worker processes.
A single worker (or one consumer per user partition) is assumed, so the
read-modify-write in ``update`` does not need a distributed lock.
"""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from collections.abc import Callable
from typing import Protocol

from redis.asyncio import Redis

from recsys.domain import UserProfile

MAX_RECENT = 50


def to_json(p: UserProfile) -> str:
    return json.dumps(
        {
            "seen": sorted(p.seen),
            "skipped": sorted(p.skipped),
            "recent_positive": p.recent_positive[-MAX_RECENT:],
            "genre_affinity": p.genre_affinity,
            "onboarding_genres": p.onboarding_genres,
        }
    )


def from_json(user_id: str, raw: str | bytes | None) -> UserProfile:
    if not raw:
        return UserProfile(user_id=user_id)
    d = json.loads(raw)
    return UserProfile(
        user_id=user_id,
        seen=set(d.get("seen", [])),
        skipped=set(d.get("skipped", [])),
        recent_positive=list(d.get("recent_positive", [])),
        genre_affinity=dict(d.get("genre_affinity", {})),
        onboarding_genres=list(d.get("onboarding_genres", [])),
    )


class ProfileStore(Protocol):
    async def get(self, user_id: str) -> UserProfile: ...
    async def update(self, user_id: str, fn: Callable[[UserProfile], None]) -> UserProfile: ...


class MemoryProfileStore:
    """Keeps the ``max_profiles`` most recently written users (LRU)."""

    def __init__(self, max_profiles: int = 5000) -> None:
        self._data: OrderedDict[str, str] = OrderedDict()
        self._lock = asyncio.Lock()
        self.max_profiles = max_profiles

    async def get(self, user_id: str) -> UserProfile:
        return from_json(user_id, self._data.get(user_id))

    async def update(self, user_id: str, fn: Callable[[UserProfile], None]) -> UserProfile:
        async with self._lock:
            p = from_json(user_id, self._data.pop(user_id, None))
            fn(p)
            self._data[user_id] = to_json(p)
            while len(self._data) > self.max_profiles:
                self._data.popitem(last=False)
            return p

    def __len__(self) -> int:
        return len(self._data)


class RedisProfileStore:
    """Profiles expire ``ttl_seconds`` after their last write (default 30 days)."""

    def __init__(self, client: Redis, prefix: str = "recsys:profile:", ttl_seconds: int = 30 * 86400):
        self.r = client
        self.p = prefix
        self.ttl = ttl_seconds

    async def get(self, user_id: str) -> UserProfile:
        return from_json(user_id, await self.r.get(self.p + user_id))

    async def update(self, user_id: str, fn: Callable[[UserProfile], None]) -> UserProfile:
        p = from_json(user_id, await self.r.get(self.p + user_id))
        fn(p)
        await self.r.set(self.p + user_id, to_json(p), ex=self.ttl)
        return p
