"""FastAPI application: /v1/recommendations, /v1/events, /v1/health, movie search,
trailers, and the demo web page at ``/``."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path as FsPath

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, Response, status
from fastapi.responses import FileResponse, PlainTextResponse

from recsys.api.guards import (
    PAGE_CSP,
    SECURITY_HEADERS,
    TOKEN_HEADER,
    GuestTokens,
    RateLimiter,
    client_ip,
    retry_after,
    shared_secret,
)
from recsys.api.metrics import Metrics
from recsys.api.schemas import (
    ID_PATTERN,
    BecauseOut,
    EventAck,
    EventIn,
    GuestOut,
    HealthOut,
    LatencyInfo,
    MovieDetailOut,
    MovieOut,
    PreferencesIn,
    PreferencesOut,
    RecommendationsOut,
    RecommendedItem,
    TrailerOut,
    UserProfileOut,
)
from recsys.bootstrap import build_recommender
from recsys.cache import VERSION_TTL_SECONDS, version_key
from recsys.config import Settings
from recsys.container import Container, build_container
from recsys.events.queue import InProcessQueue

log = logging.getLogger(__name__)
WEB_DIR = FsPath(__file__).resolve().parent.parent / "web"


def create_app(
    settings: Settings | None = None,
    container_factory: Callable[[Settings], Container] | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()

    def default_factory(s: Settings) -> Container:
        return build_container(s, build_recommender(s))

    factory = container_factory or default_factory
    guests = GuestTokens(settings.guest_secret)
    metrics = Metrics()
    limiters = {
        "read": RateLimiter(settings.rate_limit_reads_per_min),
        "write": RateLimiter(settings.rate_limit_writes_per_min),
        "guest": RateLimiter(settings.rate_limit_guests_per_min, burst=3),
    }

    def rate_limited(kind: str) -> Callable[[Request], None]:
        limiter = limiters[kind]

        def check(request: Request) -> None:
            wait = limiter.hit(f"{kind}:{client_ip(request, settings.trust_proxy)}")
            if wait > 0:
                metrics.inc("recsys_rate_limited_total", "Requests refused with 429", kind=kind)
                raise HTTPException(
                    status.HTTP_429_TOO_MANY_REQUESTS,
                    "rate limit exceeded",
                    headers={"Retry-After": retry_after(wait)},
                )

        return check

    reads = [Depends(rate_limited("read"))]
    writes = [Depends(rate_limited("write"))]

    def require_writer(request: Request, user_id: str) -> None:
        """In demo mode only a server-issued guest may change its own profile."""
        if settings.demo_mode and not guests.verify(user_id, request.headers.get(TOKEN_HEADER)):
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                "read-only profile: writes need a guest id from POST /v1/guests "
                f"and its {TOKEN_HEADER} header",
            )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        c = factory(settings)
        if c.redis is not None:
            try:
                await asyncio.wait_for(c.redis.ping(), 3.0)
            except Exception:
                # Unreachable at start (wrong URL, Redis not up): run in-memory
                # rather than refusing every write, and say so in /v1/health.
                log.error("Redis unreachable at start; falling back to in-memory backends")
                await c.close()
                c = build_container(replace(settings, redis_url=""), c.recommender)
                app.state.redis_fallback = True
        app.state.container = c
        if c.redis is not None and not guests.configured:
            try:
                guests.use_secret(await shared_secret(c.redis))
            except Exception:
                log.exception("could not read the shared guest secret; tokens reset on restart")
        try:
            await c.service.warm_trending()
        except Exception:
            log.exception("could not warm trending cache (redis down?)")
        stop = asyncio.Event()
        task = None
        if isinstance(c.queue, InProcessQueue) or settings.embedded_worker:
            task = asyncio.create_task(c.queue.consume(c.processor.handle, stop))
        app.state.worker_task = task
        try:
            yield
        finally:
            stop.set()
            if task is not None:
                await asyncio.wait([task], timeout=2)
            await c.close()

    app = FastAPI(title="Movie Recommendation Service", version="2.1.0", lifespan=lifespan)
    app.state.metrics = metrics

    @app.middleware("http")
    async def security_headers(request: Request, call_next):  # noqa: ANN001, ANN202
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] = PAGE_CSP
        return response

    def ctr(request: Request) -> Container:
        return request.app.state.container

    @app.get(
        "/v1/recommendations/{user_id}",
        response_model=RecommendationsOut,
        response_model_exclude_none=True,
        dependencies=reads,
    )
    async def recommendations(
        request: Request,
        user_id: str = Path(..., pattern=ID_PATTERN),
        limit: int = Query(10, ge=1, le=100),
        genre: str | None = Query(None, max_length=40),
    ) -> RecommendationsOut:
        c = ctr(request)
        if genre is not None:
            canon = c.recommender.catalog.canonical_genre(genre)
            if canon is None:
                raise HTTPException(
                    422,
                    f"unknown genre {genre!r}; valid: {c.recommender.catalog.genre_list}",
                )
            genre = canon
        served = await c.service.recommend(user_id, limit, genre)
        lat = served.latency
        metrics.inc("recsys_recommendations_total", "Recommendation responses", source=served.source.value)
        metrics.observe_latency(float(lat.get("total_ms", 0.0)))
        for flag, name, help_text in (
            ("cache_hit", "recsys_cache_hits_total", "Recommendation cache hits"),
            ("timed_out", "recsys_pipeline_timeouts_total", "Pipeline runs past the time budget"),
            ("busy", "recsys_pipeline_busy_total", "Requests shed because all pipeline workers were busy"),
            ("error", "recsys_pipeline_errors_total", "Pipeline exceptions served as fallback"),
        ):
            if lat.get(flag):
                metrics.inc(name, help_text)
        cat = c.recommender.catalog
        items = []
        for it in served.items:
            m = cat.meta(it.movie_id)
            items.append(
                RecommendedItem(
                    movie_id=it.movie_id,
                    title=m.title,
                    genres=list(m.genres),
                    score=round(it.score, 4),
                    breakdown=it.breakdown,
                    because=(
                        BecauseOut(movie_id=it.because, title=cat.meta(it.because).title)
                        if it.because is not None and it.because in cat
                        else None
                    ),
                )
            )
        return RecommendationsOut(
            user_id=user_id,
            source=served.source,
            genre=genre,
            items=items,
            latency=LatencyInfo(**served.latency),
        )

    @app.post(
        "/v1/events",
        response_model=EventAck,
        status_code=status.HTTP_202_ACCEPTED,
        responses={200: {"model": EventAck, "description": "duplicate event_id, ignored"}},
        dependencies=writes,
    )
    async def ingest_event(event: EventIn, request: Request, response: Response) -> EventAck:
        c = ctr(request)
        require_writer(request, event.user_id)
        if event.movie_id not in c.recommender.catalog:
            raise HTTPException(422, f"unknown movie_id {event.movie_id}")
        # scoped per user: one client cannot claim another user's event ids
        idem_key = f"idem:{event.user_id}:{event.event_id}"
        try:
            first = await c.cache.set_if_absent(idem_key, c.settings.idempotency_ttl_seconds)
        except Exception:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "idempotency store unavailable"
            ) from None
        if not first:
            response.status_code = status.HTTP_200_OK
            metrics.inc("recsys_events_total", "Ingested events", status="duplicate")
            return EventAck(event_id=event.event_id, status="duplicate")
        try:
            await c.queue.publish(event.model_dump(mode="json"))
        except asyncio.QueueFull:
            await c.cache.delete(idem_key)
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS, "event queue full", headers={"Retry-After": "2"}
            ) from None
        except Exception:
            await c.cache.delete(idem_key)  # let the client retry
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "event queue unavailable") from None
        metrics.inc("recsys_events_total", "Ingested events", status="accepted", type=event.event_type.value)
        return EventAck(event_id=event.event_id, status="accepted")

    @app.post(
        "/v1/guests",
        response_model=GuestOut,
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(rate_limited("guest"))],
    )
    async def new_guest() -> GuestOut:
        """Issue a guest id and the token that authorises writes to it."""
        user_id, token = guests.new_guest()
        return GuestOut(user_id=user_id, token=token)

    @app.put("/v1/users/{user_id}/preferences", response_model=PreferencesOut, dependencies=writes)
    async def set_preferences(
        body: PreferencesIn, request: Request, user_id: str = Path(..., pattern=ID_PATTERN)
    ) -> PreferencesOut:
        """Onboarding genres used to blend cold-start recommendations."""
        c = ctr(request)
        require_writer(request, user_id)
        cat = c.recommender.catalog
        canon = [cat.canonical_genre(g) for g in body.genres]
        valid = list(dict.fromkeys(g for g in canon if g))
        ignored = [g for g, cg in zip(body.genres, canon) if cg is None]
        if not valid:
            raise HTTPException(422, f"no valid genres in {body.genres}")

        def apply(p):  # type: ignore[no-untyped-def]
            p.onboarding_genres = valid

        try:
            await c.profiles.update(user_id, apply)
        except Exception:
            log.exception("profile store write failed")
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "profile store unavailable") from None
        await c.cache.incr(version_key(user_id), ttl=VERSION_TTL_SECONDS)
        return PreferencesOut(user_id=user_id, genres=valid, ignored=ignored)

    def movie_out(c: Container, movie_id: int) -> MovieOut:
        m = c.recommender.catalog.meta(movie_id)
        return MovieOut(movie_id=m.movie_id, title=m.title, year=m.year, genres=list(m.genres))

    @app.get("/", include_in_schema=False)
    async def demo_page() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", media_type="text/html")

    @app.get("/v1/genres", response_model=list[str])
    async def genres(request: Request) -> list[str]:
        return ctr(request).recommender.catalog.genre_list

    @app.get("/v1/movies/search", response_model=list[MovieOut], dependencies=reads)
    async def search_movies(
        request: Request,
        q: str = Query(..., min_length=1, max_length=100),
        limit: int = Query(8, ge=1, le=25),
    ) -> list[MovieOut]:
        c = ctr(request)
        ids = await asyncio.to_thread(c.recommender.catalog.search, q, limit, c.recommender.index.popularity)
        return [movie_out(c, m) for m in ids]

    @app.get("/v1/movies/{movie_id}", response_model=MovieDetailOut, dependencies=reads)
    async def movie_detail(request: Request, movie_id: int = Path(..., ge=1)) -> MovieDetailOut:
        c = ctr(request)
        if movie_id not in c.recommender.catalog:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"unknown movie_id {movie_id}")
        info = await asyncio.to_thread(c.trailers.get, movie_id)
        trailer = TrailerOut(**{k: v for k, v in info.as_dict().items() if k != "movie_id"})
        return MovieDetailOut(**movie_out(c, movie_id).model_dump(), trailer=trailer)

    @app.get("/v1/users/{user_id}/profile", response_model=UserProfileOut, dependencies=reads)
    async def user_profile(request: Request, user_id: str = Path(..., pattern=ID_PATTERN)) -> UserProfileOut:
        c = ctr(request)
        p = await c.service.profile(user_id)
        cat = c.recommender.catalog
        likes = [movie_out(c, m) for m in reversed(p.recent_positive[-8:]) if m in cat]
        return UserProfileOut(
            user_id=user_id,
            is_new=c.recommender.is_cold_start(p),
            onboarding_genres=p.onboarding_genres,
            recent_likes=likes,
            seen_count=len(p.seen),
            skipped_count=len(p.skipped),
        )

    @app.get("/v1/demo/users", response_model=list[str])
    async def demo_users(request: Request, limit: int = Query(6, ge=1, le=20)) -> list[str]:
        """Existing users with a decent history, for the demo page's picker."""
        profiles = ctr(request).recommender.index.base_profiles
        ranked = sorted(profiles.values(), key=lambda p: (-min(len(p.recent_positive), 30), p.user_id))
        return [p.user_id for p in ranked[: limit * 5 : 5]]

    @app.get("/v1/health", response_model=HealthOut)
    async def health(request: Request, response: Response) -> HealthOut:
        c = ctr(request)
        cat = c.recommender.catalog
        store = {
            "ok": len(cat) > 0,
            "movies": len(cat),
            "users_indexed": len(c.recommender.index.base_profiles),
            "data_source": c.recommender.data_source,
            "trailers": "tmdb" if c.trailers.tmdb_enabled else "youtube_search",
            "demo_mode": settings.demo_mode,
        }
        if c.redis is None:
            redis_state = (
                "unreachable_at_start"
                if getattr(request.app.state, "redis_fallback", False)
                else "not_configured"
            )
        else:
            try:
                redis_state = "ok" if await asyncio.wait_for(c.redis.ping(), 1.0) else "down"
            except Exception:
                redis_state = "down"
        try:
            depth = await c.queue.depth()
        except Exception:
            depth = -1
        queue = {"backend": c.queue.backend, "depth": depth, "processed": c.processor.processed}
        # Only a broken model makes the instance unhealthy. A Redis outage is
        # "degraded": recommendations still work (fallbacks, base profiles), and
        # a 503 here would make the host restart an instance that can serve.
        if not store["ok"]:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        state = "ok" if store["ok"] and redis_state != "down" else "degraded"
        return HealthOut(status=state, store=store, redis=redis_state, queue=queue)

    @app.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
    async def metrics_endpoint(request: Request) -> PlainTextResponse:
        c = ctr(request)
        try:
            depth = float(await c.queue.depth())
        except Exception:
            depth = -1.0
        gauges = {
            "recsys_event_queue_depth": ("Events waiting to be processed", depth),
            "recsys_events_processed": ("Events applied by this process's worker", c.processor.processed),
            "recsys_pipeline_workers_busy": (
                "Pipeline worker slots in use",
                c.settings.pipeline_workers - c.service.free_slots(),
            ),
        }
        if hasattr(c.profiles, "__len__"):
            gauges["recsys_profiles_in_memory"] = ("Online user profiles held in memory", len(c.profiles))
        return PlainTextResponse(metrics.render(gauges), media_type="text/plain; version=0.0.4")

    return app
