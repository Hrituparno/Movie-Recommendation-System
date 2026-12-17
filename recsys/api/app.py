"""FastAPI application: /v1/recommendations, /v1/events, /v1/health."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Path, Query, Request, Response, status

from recsys.api.schemas import (
    ID_PATTERN,
    EventAck,
    EventIn,
    HealthOut,
    LatencyInfo,
    PreferencesIn,
    PreferencesOut,
    RecommendationsOut,
    RecommendedItem,
)
from recsys.bootstrap import build_recommender
from recsys.cache import version_key
from recsys.config import Settings
from recsys.container import Container, build_container
from recsys.events.queue import InProcessQueue

log = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    container_factory: Callable[[Settings], Container] | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()

    def default_factory(s: Settings) -> Container:
        return build_container(s, build_recommender(s))

    factory = container_factory or default_factory

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        c = factory(settings)
        app.state.container = c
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

    app = FastAPI(title="Movie Recommendation Service", version="2.0.0", lifespan=lifespan)

    def ctr(request: Request) -> Container:
        return request.app.state.container

    @app.get(
        "/v1/recommendations/{user_id}",
        response_model=RecommendationsOut,
        response_model_exclude_none=True,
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
    )
    async def ingest_event(event: EventIn, request: Request, response: Response) -> EventAck:
        c = ctr(request)
        if event.movie_id not in c.recommender.catalog:
            raise HTTPException(422, f"unknown movie_id {event.movie_id}")
        idem_key = f"idem:{event.event_id}"
        try:
            first = await c.cache.set_if_absent(idem_key, c.settings.idempotency_ttl_seconds)
        except Exception:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "idempotency store unavailable"
            ) from None
        if not first:
            response.status_code = status.HTTP_200_OK
            return EventAck(event_id=event.event_id, status="duplicate")
        try:
            await c.queue.publish(event.model_dump(mode="json"))
        except Exception:
            await c.cache.delete(idem_key)  # let the client retry
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "event queue unavailable") from None
        return EventAck(event_id=event.event_id, status="accepted")

    @app.put("/v1/users/{user_id}/preferences", response_model=PreferencesOut)
    async def set_preferences(
        body: PreferencesIn, request: Request, user_id: str = Path(..., pattern=ID_PATTERN)
    ) -> PreferencesOut:
        """Onboarding genres used to blend cold-start recommendations."""
        c = ctr(request)
        cat = c.recommender.catalog
        canon = [cat.canonical_genre(g) for g in body.genres]
        valid = list(dict.fromkeys(g for g in canon if g))
        ignored = [g for g, cg in zip(body.genres, canon) if cg is None]
        if not valid:
            raise HTTPException(422, f"no valid genres in {body.genres}")

        def apply(p):  # type: ignore[no-untyped-def]
            p.onboarding_genres = valid

        await c.profiles.update(user_id, apply)
        await c.cache.incr(version_key(user_id))
        return PreferencesOut(user_id=user_id, genres=valid, ignored=ignored)

    @app.get("/v1/health", response_model=HealthOut)
    async def health(request: Request, response: Response) -> HealthOut:
        c = ctr(request)
        cat = c.recommender.catalog
        store = {
            "ok": len(cat) > 0,
            "movies": len(cat),
            "users_indexed": len(c.recommender.index.base_profiles),
        }
        if c.redis is None:
            redis_state = "not_configured"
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
        ok = bool(store["ok"]) and redis_state != "down"
        if not ok:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthOut(status="ok" if ok else "degraded", store=store, redis=redis_state, queue=queue)

    return app
