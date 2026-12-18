"""Phase-1 hardening: event-loop health, backpressure, rating prior, guest-only
writes, rate limits, bounded state, search and trailer queries."""

import asyncio
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from recsys.api.guards import GuestTokens, RateLimiter
from recsys.cache import MemoryCache
from recsys.container import build_container
from recsys.domain import Source, UserProfile
from recsys.events.processor import EventProcessor
from recsys.services.trailers import TrailerService
from recsys.store.profiles import MemoryProfileStore
from tests.conftest import _client, known_user

# --------------------------------------------------------------- event loop


@pytest.mark.asyncio
async def test_slow_pipeline_does_not_block_event_loop(shared_recommender, settings, monkeypatch):
    c = build_container(replace(settings, pipeline_timeout_ms=80), shared_recommender)
    uid = known_user(shared_recommender)

    def slow_rank(*args, **kwargs):
        time.sleep(0.3)  # CPU-bound stand-in that holds its worker thread
        return []

    monkeypatch.setattr(shared_recommender, "rank", slow_rank)
    gaps: list[float] = []
    stop = asyncio.Event()

    async def ticker():
        last = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.002)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    t = asyncio.create_task(ticker())
    served = await c.service.recommend(uid, 10, None)
    stop.set()
    await t
    assert served.source is Source.FALLBACK_TRENDING and served.latency["timed_out"]
    assert served.latency["total_ms"] < 250
    assert max(gaps) < 0.05  # the loop kept ticking while the pipeline ran
    await c.close()


@pytest.mark.asyncio
async def test_busy_pool_serves_fallback_without_queueing(shared_recommender, settings, monkeypatch):
    c = build_container(replace(settings, pipeline_workers=1, pipeline_timeout_ms=1000), shared_recommender)
    uid = known_user(shared_recommender)
    release = threading.Event()

    def blocked_rank(*args, **kwargs):
        release.wait(2)
        return []

    monkeypatch.setattr(shared_recommender, "rank", blocked_rank)
    first = asyncio.create_task(c.service.recommend(uid, 10, None))
    await asyncio.sleep(0.05)  # first request now holds the only worker
    t0 = time.perf_counter()
    second = await c.service.recommend(uid, 10, "Comedy")
    assert second.source is Source.FALLBACK_TRENDING and second.latency.get("busy") is True
    assert time.perf_counter() - t0 < 0.2
    release.set()
    await first
    monkeypatch.undo()
    # the slot was released when the blocked job finished
    third = await c.service.recommend(uid, 10, "Drama")
    assert third.source is Source.PERSONALIZED
    await c.close()


# ------------------------------------------------------------ rating prior


def test_unrated_titles_rank_below_typical_rated_titles(shared_recommender):
    idx = shared_recommender.index
    rated = idx.rating_count > 0
    unrated_conf = float(idx.rating_confidence[~rated][0])
    assert unrated_conf < np.percentile(idx.rating_confidence[rated], 10)
    # more evidence at the same mean -> more confidence
    assert idx.rating_confidence[rated].max() > unrated_conf


def test_personalised_lists_skip_never_watched_filler(shared_recommender):
    uid = known_user(shared_recommender)
    idx, cat = shared_recommender.index, shared_recommender.catalog
    cands = shared_recommender.generate_candidates(idx.base_profile(uid), "Horror")
    assert cands
    assert all(idx.popularity[cat.index[c.movie_id]] > 0 for c in cands)


# ----------------------------------------------------------- guest writes


@pytest.fixture()
def demo_client(settings, shared_recommender):
    s = replace(settings, demo_mode=True, guest_secret="test-secret", rate_limit_writes_per_min=600)
    yield from _client(s, shared_recommender)


def _event(eid, user, movie=1, etype="view"):
    return {"event_id": eid, "user_id": user, "movie_id": movie, "event_type": etype}


def test_demo_mode_only_issued_guests_can_write(demo_client):
    g = demo_client.post("/v1/guests")
    assert g.status_code == 201
    user, token = g.json()["user_id"], g.json()["token"]
    assert user.startswith("guest-")
    ok = demo_client.post("/v1/events", json=_event("a1", user), headers={"X-Guest-Token": token})
    assert ok.status_code == 202
    prefs = demo_client.put(
        f"/v1/users/{user}/preferences", json={"genres": ["Comedy"]}, headers={"X-Guest-Token": token}
    )
    assert prefs.status_code == 200

    # no token, a forged token, another guest's token, a dataset user
    assert demo_client.post("/v1/events", json=_event("a2", user)).status_code == 403
    forged = {"X-Guest-Token": "x" * 24}
    assert demo_client.post("/v1/events", json=_event("a3", user), headers=forged).status_code == 403
    other = demo_client.post("/v1/guests").json()
    stolen = {"X-Guest-Token": other["token"]}
    assert demo_client.post("/v1/events", json=_event("a4", user), headers=stolen).status_code == 403
    dataset_user = known_user(demo_client.app.state.container.recommender)
    blocked = demo_client.put(
        f"/v1/users/{dataset_user}/preferences", json={"genres": ["Comedy"]}, headers={"X-Guest-Token": token}
    )
    assert blocked.status_code == 403
    # reads stay open
    assert demo_client.get(f"/v1/recommendations/{dataset_user}?limit=3").status_code == 200
    assert demo_client.get("/v1/health").json()["store"]["demo_mode"] is True


def test_guest_tokens():
    a, b = GuestTokens("s1"), GuestTokens("s2")
    user, token = a.new_guest()
    assert a.verify(user, token)
    assert not b.verify(user, token)  # different secret (e.g. after a restart)
    assert not a.verify("42", a.sign("42"))  # non-guest ids are never writable
    assert not a.verify(user, None)


def test_event_ids_are_scoped_per_user(memory_client):
    r1 = memory_client.post("/v1/events", json=_event("same-id", "u-one"))
    r2 = memory_client.post("/v1/events", json=_event("same-id", "u-two"))
    assert r1.status_code == 202 and r2.status_code == 202
    assert memory_client.post("/v1/events", json=_event("same-id", "u-one")).json()["status"] == "duplicate"


# -------------------------------------------------------------- rate limits


def test_rate_limiter_bucket():
    rl = RateLimiter(per_minute=60, burst=3)
    assert [rl.hit("ip", now=0.0) for _ in range(3)] == [0.0, 0.0, 0.0]
    assert rl.hit("ip", now=0.0) == pytest.approx(1.0)  # 1 token/s refill
    assert rl.hit("ip", now=1.0) == 0.0
    assert rl.hit("other-ip", now=1.0) == 0.0  # separate bucket


def test_rate_limit_returns_429_with_retry_after(settings, shared_recommender):
    # 3/min -> burst of 1: the first write passes, the next is limited
    gen = _client(replace(settings, rate_limit_writes_per_min=3), shared_recommender)
    client = next(gen)
    assert client.post("/v1/events", json=_event("r1", "rl")).status_code == 202
    limited = client.post("/v1/events", json=_event("r2", "rl"))
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    assert client.get("/v1/health").status_code == 200  # reads use their own bucket
    gen.close()


# ------------------------------------------------------------ bounded state


@pytest.mark.asyncio
async def test_profile_store_keeps_most_recent_users():
    store = MemoryProfileStore(max_profiles=3)
    for i in range(5):
        await store.update(f"u{i}", lambda p: p.seen.add(1))
    assert len(store) == 3
    assert (await store.get("u0")).seen == set()  # evicted
    assert (await store.get("u4")).seen == {1}


@pytest.mark.asyncio
async def test_per_user_item_cap(shared_recommender):
    store = MemoryProfileStore()
    proc = EventProcessor(shared_recommender.catalog, store, MemoryCache(), max_items_per_user=5)
    movies = [int(m) for m in shared_recommender.catalog.movie_ids[:10]]
    for i, m in enumerate(movies):
        await proc.handle(_event(f"c{i}", "capped", m, "skip"))
    p = await store.get("capped")
    assert len(p.skipped) == 5
    assert p.genre_affinity  # later events still shape affinity


# --------------------------------------------------------- search, trailers


@pytest.mark.parametrize(
    "query,expected",
    [
        ("toystory", "Toy Story (1995)"),
        ("toy story", "Toy Story (1995)"),
        ("avengrs", "Avengers"),
        ("shawshank", "Shawshank Redemption, The (1994)"),
        ("3 idiots", "3 Idiots (2009)"),
    ],
)
def test_search_tolerates_typos(shared_recommender, query, expected):
    cat = shared_recommender.catalog
    titles = [cat.meta(m).title for m in cat.search(query, 5, shared_recommender.index.popularity)]
    assert any(expected in t for t in titles), titles


@pytest.mark.parametrize("query", ["the", "of the", "a", " ", "##"])
def test_stop_word_queries_return_nothing(shared_recommender, query):
    assert shared_recommender.catalog.search(query, 5) == []


def test_trailer_search_uses_natural_title(shared_recommender):
    url = TrailerService(shared_recommender.catalog, {}).search_url(58559)  # Dark Knight, The (2008)
    assert "search_query=The+Dark+Knight+2008+official+trailer" in url


def test_cold_start_still_works_for_new_profile(shared_recommender):
    res = shared_recommender.recommend(UserProfile("fresh"), limit=5)
    assert res.source is Source.COLD_START and len(res.items) == 5
