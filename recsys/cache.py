"""Async key-value cache with Redis and in-memory implementations.

Per-user invalidation uses a version counter: list keys embed
``ver:{user_id}``, so a single INCR makes every cached list for that user
unreachable without a SCAN/DEL sweep.
"""

from __future__ import annotations

import json
import time
from typing import Any, Protocol

from redis.asyncio import Redis


class Cache(Protocol):
    async def get_json(self, key: str) -> Any | None: ...
    async def set_json(self, key: str, value: Any, ttl: int | None = None) -> None: ...
    async def set_if_absent(self, key: str, ttl: int) -> bool: ...
    async def delete(self, key: str) -> None: ...
    async def incr(self, key: str, ttl: int | None = None) -> int: ...
    async def get_int(self, key: str) -> int: ...
    async def ping(self) -> bool: ...
    async def clear(self) -> None: ...


class MemoryCache:
    def __init__(self, sweep_at: int = 50_000) -> None:
        self._data: dict[str, tuple[Any, float | None]] = {}
        self._sweep_at = sweep_at

    def _maybe_sweep(self) -> None:
        """Drop expired keys once the dict grows, so a public demo can't grow it forever."""
        if len(self._data) < self._sweep_at:
            return
        now = time.monotonic()
        for k in [k for k, (_, exp) in self._data.items() if exp is not None and exp < now]:
            del self._data[k]

    def _get(self, key: str) -> Any | None:
        item = self._data.get(key)
        if item is None:
            return None
        value, exp = item
        if exp is not None and exp < time.monotonic():
            self._data.pop(key, None)
            return None
        return value

    async def get_json(self, key: str) -> Any | None:
        v = self._get(key)
        return None if v is None else json.loads(v)

    async def set_json(self, key: str, value: Any, ttl: int | None = None) -> None:
        self._maybe_sweep()
        self._data[key] = (json.dumps(value), time.monotonic() + ttl if ttl else None)

    async def set_if_absent(self, key: str, ttl: int) -> bool:
        self._maybe_sweep()
        if self._get(key) is not None:
            return False
        self._data[key] = ("1", time.monotonic() + ttl)
        return True

    async def delete(self, key: str) -> None:
        self._data.pop(key, None)

    async def incr(self, key: str, ttl: int | None = None) -> int:
        v = int(self._get(key) or 0) + 1
        self._data[key] = (str(v), time.monotonic() + ttl if ttl else None)
        return v

    async def get_int(self, key: str) -> int:
        return int(self._get(key) or 0)

    async def ping(self) -> bool:
        return True

    async def clear(self) -> None:
        self._data.clear()


class RedisCache:
    def __init__(self, client: Redis, prefix: str = "recsys:"):
        self.r = client
        self.p = prefix

    async def get_json(self, key: str) -> Any | None:
        v = await self.r.get(self.p + key)
        return None if v is None else json.loads(v)

    async def set_json(self, key: str, value: Any, ttl: int | None = None) -> None:
        await self.r.set(self.p + key, json.dumps(value), ex=ttl)

    async def set_if_absent(self, key: str, ttl: int) -> bool:
        return bool(await self.r.set(self.p + key, "1", ex=ttl, nx=True))

    async def delete(self, key: str) -> None:
        await self.r.delete(self.p + key)

    async def incr(self, key: str, ttl: int | None = None) -> int:
        if ttl is None:
            return int(await self.r.incr(self.p + key))
        async with self.r.pipeline(transaction=True) as pipe:
            value, _ = await pipe.incr(self.p + key).expire(self.p + key, ttl).execute()
        return int(value)

    async def get_int(self, key: str) -> int:
        v = await self.r.get(self.p + key)
        return int(v) if v is not None else 0

    async def ping(self) -> bool:
        try:
            return bool(await self.r.ping())
        except Exception:
            return False

    async def clear(self) -> None:
        async for k in self.r.scan_iter(match=self.p + "rec:*"):
            await self.r.delete(k)


def rec_key(user_id: str, version: int, genre: str | None, limit: int) -> str:
    return f"rec:{user_id}:v{version}:{(genre or '*').lower()}:{limit}"


# Version counters expire with the profiles they track; losing one only means a
# cached list (60 s TTL) may be reused once.
VERSION_TTL_SECONDS = 30 * 86400


def version_key(user_id: str) -> str:
    return f"ver:{user_id}"


def trending_key(genre: str | None) -> str:
    return f"trending:{(genre or '__all__').lower()}"
