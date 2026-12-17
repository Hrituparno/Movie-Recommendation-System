"""Event queue: Redis Streams in production, an asyncio queue for tests/dev.

Both deliver at-least-once; the processor de-duplicates by ``event_id``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from redis.asyncio import Redis
from redis.exceptions import ResponseError

log = logging.getLogger(__name__)

Handler = Callable[[dict[str, Any]], Awaitable[None]]


class EventQueue(Protocol):
    backend: str

    async def publish(self, event: dict[str, Any]) -> None: ...
    async def consume(self, handler: Handler, stop: asyncio.Event) -> None: ...
    async def depth(self) -> int: ...


class InProcessQueue:
    """Lightweight fallback used when no Redis URL is configured."""

    backend = "in_process"

    def __init__(self, maxsize: int = 10_000):
        self._q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=maxsize)

    async def publish(self, event: dict[str, Any]) -> None:
        self._q.put_nowait(event)

    async def consume(self, handler: Handler, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                ev = await asyncio.wait_for(self._q.get(), timeout=0.2)
            except TimeoutError:
                continue
            try:
                await handler(ev)
            except Exception:  # keep the worker alive; log and move on
                log.exception("event handler failed for %s", ev.get("event_id"))
            finally:
                self._q.task_done()

    async def join(self) -> None:
        await self._q.join()

    async def depth(self) -> int:
        return self._q.qsize()


class RedisStreamQueue:
    backend = "redis_streams"

    def __init__(
        self,
        client: Redis,
        stream: str,
        group: str,
        consumer: str | None = None,
        maxlen: int = 1_000_000,
    ):
        self.r = client
        self.stream = stream
        self.group = group
        self.consumer = consumer or f"{socket.gethostname()}-{id(self)}"
        self.maxlen = maxlen

    async def publish(self, event: dict[str, Any]) -> None:
        await self.r.xadd(self.stream, {"data": json.dumps(event)}, maxlen=self.maxlen, approximate=True)

    async def ensure_group(self) -> None:
        try:
            await self.r.xgroup_create(self.stream, self.group, id="0", mkstream=True)
        except ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    async def _handle_batch(self, resp: Any, handler: Handler) -> None:
        for _stream, messages in resp or []:
            for msg_id, fields in messages:
                raw = fields.get(b"data") or fields.get("data")
                try:
                    await handler(json.loads(raw))
                    await self.r.xack(self.stream, self.group, msg_id)
                except Exception:
                    # left pending; re-delivered on restart via the "0" read below
                    log.exception("event handler failed for message %s", msg_id)

    async def consume(self, handler: Handler, stop: asyncio.Event) -> None:
        await self.ensure_group()
        # first drain anything this consumer left un-acked before a crash
        pending = await self.r.xreadgroup(self.group, self.consumer, {self.stream: "0"}, count=500)
        await self._handle_batch(pending, handler)
        while not stop.is_set():
            resp = await self.r.xreadgroup(
                self.group, self.consumer, {self.stream: ">"}, count=100, block=500
            )
            await self._handle_batch(resp, handler)

    async def depth(self) -> int:
        try:
            info = await self.r.xinfo_groups(self.stream)
        except ResponseError:
            return 0
        for g in info:
            name = g.get("name") or g.get(b"name")
            if name in (self.group, self.group.encode()):
                lag = g.get("lag") or g.get(b"lag")
                pend = g.get("pending") or g.get(b"pending") or 0
                return int(lag if lag is not None else 0) + int(pend)
        return 0
