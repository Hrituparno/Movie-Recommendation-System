"""Abuse protection for a public deployment: guest tokens and rate limits.

* **Guest tokens.** In demo mode, profile writes are accepted only for
  ``guest-*`` ids that this server issued (``POST /v1/guests``). The token is an
  HMAC of the id, so no server-side storage is needed. Dataset users (MovieLens
  ids) become read-only, so one visitor cannot change what others see.
* **Rate limits.** In-process token buckets per client IP and route class.
  Buckets are kept in a bounded LRU so a flood of IPs cannot grow memory.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import math
import secrets
import threading
import time
from collections import OrderedDict

from fastapi import Request

GUEST_PREFIX = "guest-"
TOKEN_HEADER = "X-Guest-Token"


class GuestTokens:
    def __init__(self, secret: str):
        # no secret configured -> a random one per process; tokens then expire on
        # restart, which matches the in-memory profile store's lifetime. With
        # Redis, the app swaps in a secret shared through Redis (use_secret).
        self._key = (secret or secrets.token_hex(32)).encode()
        self.configured = bool(secret)

    def use_secret(self, secret: str) -> None:
        self._key = secret.encode()

    def new_guest(self) -> tuple[str, str]:
        user_id = GUEST_PREFIX + secrets.token_hex(6)
        return user_id, self.sign(user_id)

    def sign(self, user_id: str) -> str:
        mac = hmac.new(self._key, user_id.encode(), hashlib.sha256).digest()[:18]
        return base64.urlsafe_b64encode(mac).decode().rstrip("=")

    def verify(self, user_id: str, token: str | None) -> bool:
        if not token or not user_id.startswith(GUEST_PREFIX):
            return False
        return hmac.compare_digest(self.sign(user_id), token)


class RateLimiter:
    """Token bucket: ``per_minute`` sustained, bursts up to ``burst``."""

    def __init__(self, per_minute: int, burst: int | None = None, max_keys: int = 10_000):
        self.rate = per_minute / 60.0
        self.capacity = float(burst if burst is not None else max(1, per_minute // 3))
        self.max_keys = max_keys
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._lock = threading.Lock()

    def hit(self, key: str, now: float | None = None) -> float:
        """Take one token. Returns 0 if allowed, else seconds until the next token."""
        if self.rate <= 0:
            return 0.0
        now = time.monotonic() if now is None else now
        with self._lock:
            tokens, last = self._buckets.pop(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1.0:
                tokens -= 1.0
                wait = 0.0
            else:
                wait = (1.0 - tokens) / self.rate
            self._buckets[key] = (tokens, now)
            while len(self._buckets) > self.max_keys:
                self._buckets.popitem(last=False)
            return wait


def client_ip(request: Request, trust_proxy: bool) -> str:
    """Client address. Behind one trusted proxy (Render, a load balancer) the
    real client is the *last* X-Forwarded-For entry: earlier entries can be
    forged by the client itself."""
    if trust_proxy:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def retry_after(wait: float) -> str:
    return str(max(1, math.ceil(wait)))


async def shared_secret(redis, key: str = "recsys:meta:guest_secret") -> str:  # noqa: ANN001
    """Get-or-create a signing secret kept in Redis, so guest tokens survive
    restarts and work across instances without putting a secret in config."""
    await redis.set(key, secrets.token_hex(32), nx=True)
    value = await redis.get(key)
    return value.decode() if isinstance(value, bytes) else str(value)


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
# The demo page only: inline script/style (single-file page), YouTube embeds and
# TMDB posters. /docs keeps its own CDN assets, so it gets no CSP.
PAGE_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://www.youtube.com; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data: https://image.tmdb.org; "
    "frame-src https://www.youtube-nocookie.com https://www.youtube.com; "
    "connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'"
)
