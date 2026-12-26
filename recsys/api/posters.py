"""Serve TMDB posters from this app's own domain.

image.tmdb.org is blocked on some networks (notably Jio in India), so a page
that links to it directly shows broken posters there. The server (outside
those networks) fetches each poster once, keeps recent ones in a small
in-memory LRU, and browsers cache them for 30 days.

Only TMDB's poster sizes and file names are accepted, so the route can't be
used to fetch arbitrary URLs.
"""

from __future__ import annotations

import asyncio
import logging
import re
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Callable

log = logging.getLogger(__name__)

TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p"
SIZES = frozenset({"w185", "w342", "w500"})
NAME = re.compile(r"^[A-Za-z0-9_-]{4,80}\.(jpg|jpeg|png|webp)$")
USER_AGENT = "MovieRecommendationSystem/1.0 (+https://github.com/Hrituparno/Movie-Recommendation-System)"

# (status, body, content-type); status 404 means "TMDB has no such image"
Fetch = Callable[[str], tuple[int, bytes, str]]


class PosterUnavailable(Exception):
    """TMDB could not be reached or answered with an error."""


def fetch_url(url: str, timeout: float = 6.0) -> tuple[int, bytes, str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https host)
            return resp.status, resp.read(2_000_000), resp.headers.get_content_type()
    except urllib.error.HTTPError as e:
        return e.code, b"", ""


def valid(size: str, name: str) -> bool:
    return size in SIZES and bool(NAME.match(name))


class PosterProxy:
    def __init__(self, fetch: Fetch = fetch_url, max_bytes: int = 16 * 2**20, concurrency: int = 8):
        self._fetch = fetch
        self._max_bytes = max_bytes
        self._bytes = 0
        self._cache: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
        self._missing: set[str] = set()
        self._inflight: dict[str, asyncio.Future] = {}
        self._sem = asyncio.Semaphore(concurrency)

    def _remember(self, key: str, body: bytes, ctype: str) -> None:
        if len(body) > self._max_bytes // 8:
            return
        self._cache[key] = (body, ctype)
        self._bytes += len(body)
        while self._bytes > self._max_bytes and self._cache:
            _k, (old, _t) = self._cache.popitem(last=False)
            self._bytes -= len(old)

    async def get(self, size: str, name: str) -> tuple[bytes, str] | None:
        """(body, content type), or None when TMDB has no such poster.

        Raises PosterUnavailable when TMDB can't be reached."""
        key = f"{size}/{name}"
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        if key in self._missing:
            return None
        pending = self._inflight.get(key)
        if pending is not None:  # the same poster is already being fetched
            return await asyncio.shield(pending)
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._inflight[key] = fut
        try:
            result = await self._load(key)
            fut.set_result(result)
            return result
        except Exception as e:
            fut.set_exception(e)
            fut.exception()  # mark retrieved, so waiting-free failures don't warn
            raise
        finally:
            del self._inflight[key]

    async def _load(self, key: str) -> tuple[bytes, str] | None:
        async with self._sem:
            try:
                status, body, ctype = await asyncio.to_thread(self._fetch, f"{TMDB_IMAGE_BASE}/{key}")
            except Exception as e:
                log.warning("poster fetch failed for %s: %s", key, type(e).__name__)
                raise PosterUnavailable(key) from e
        if status == 404:
            if len(self._missing) < 10_000:
                self._missing.add(key)
            return None
        if status != 200 or not body or not ctype.startswith("image/"):
            raise PosterUnavailable(f"{key}: HTTP {status}")
        self._remember(key, body, ctype)
        return body, ctype
