import asyncio

import fakeredis
import pytest

from recsys.cache import MemoryCache, RedisCache, version_key
from recsys.events.processor import EventProcessor
from recsys.events.queue import InProcessQueue, RedisStreamQueue
from recsys.store.profiles import MemoryProfileStore, RedisProfileStore
from tests.conftest import known_user, wait_until


def _event(eid, user, movie, etype="view", rating=None):
    e = {"event_id": eid, "user_id": user, "movie_id": movie, "event_type": etype}
    if rating is not None:
        e["rating"] = rating
    return e


def test_duplicate_event_id_is_ignored(client):
    c = client.app.state.container
    movie = int(c.recommender.catalog.movie_ids[0])
    ev = _event("evt-dup-1", "idem-user", movie, "rating", 4.5)

    first = client.post("/v1/events", json=ev)
    assert first.status_code == 202
    assert first.json() == {"event_id": "evt-dup-1", "status": "accepted"}
    for _ in range(3):  # client retries
        r = client.post("/v1/events", json=ev)
        assert r.status_code == 200
        assert r.json()["status"] == "duplicate"

    assert wait_until(lambda: c.processor.processed >= 1)
    profile = client.portal.call(c.profiles.get, "idem-user")
    assert profile.recent_positive == [movie]
    # rating applied exactly once
    genres = c.recommender.catalog.meta(movie).genres
    expected = (4.5 - c.recommender.index.global_mean) / len(genres)
    assert profile.genre_affinity[genres[0]] == pytest.approx(expected)
    assert c.processor.processed == 1


def test_event_validation(memory_client):
    base = {"event_id": "v1", "user_id": "u", "movie_id": 1}
    bad = [
        {"event_type": "rating"},  # rating missing
        {"event_type": "view", "rating": 3},  # rating on non-rating event
        {"event_type": "like"},  # unknown type
        {"event_type": "view", "extra": 1},  # unknown field
        {"movie_id": 10**9, "event_type": "view"},  # unknown movie
        {"event_type": "rating", "rating": 7},  # out of range
        {"event_type": "view", "event_id": ""},  # empty id
    ]
    for patch in bad:
        assert memory_client.post("/v1/events", json={**base, **patch}).status_code == 422, patch


def test_high_signal_event_invalidates_cache(client):
    c = client.app.state.container
    uid = known_user(c.recommender)
    r1 = client.get(f"/v1/recommendations/{uid}?limit=5").json()
    r2 = client.get(f"/v1/recommendations/{uid}?limit=5").json()
    assert r1["latency"]["cache_hit"] is False and r2["latency"]["cache_hit"] is True

    top = r1["items"][0]["movie_id"]
    assert client.post("/v1/events", json=_event(f"skip-{uid}", uid, top, "skip")).status_code == 202
    assert wait_until(lambda: client.portal.call(c.cache.get_int, version_key(uid)) >= 1)

    r3 = client.get(f"/v1/recommendations/{uid}?limit=5").json()
    assert r3["latency"]["cache_hit"] is False
    assert top not in [i["movie_id"] for i in r3["items"]]


def test_low_signal_event_keeps_cache_but_filters_seen(memory_client):
    c = memory_client.app.state.container
    uid = known_user(c.recommender)
    r1 = memory_client.get(f"/v1/recommendations/{uid}?limit=5").json()
    top = r1["items"][0]["movie_id"]
    memory_client.post("/v1/events", json=_event(f"view-{uid}", uid, top, "view"))
    assert wait_until(lambda: c.processor.processed >= 1)
    r2 = memory_client.get(f"/v1/recommendations/{uid}?limit=5").json()
    assert r2["latency"]["cache_hit"] is True  # views don't invalidate...
    assert top not in [i["movie_id"] for i in r2["items"]]  # ...but watched titles are filtered


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["memory", "redis"])
async def test_processor_dedupes_redelivery(shared_recommender, backend):
    if backend == "redis":
        r = fakeredis.FakeAsyncRedis()
        cache, profiles = RedisCache(r), RedisProfileStore(r)
    else:
        cache, profiles = MemoryCache(), MemoryProfileStore()
    proc = EventProcessor(shared_recommender.catalog, profiles, cache)
    movie = int(shared_recommender.catalog.movie_ids[10])
    ev = _event("redeliver-1", "u", movie, "skip")
    await proc.handle(ev)
    await proc.handle(ev)  # at-least-once queue redelivers
    assert proc.processed == 1 and proc.duplicates == 1
    p = await profiles.get("u")
    assert p.skipped == {movie}
    assert await cache.get_int(version_key("u")) == 1


@pytest.mark.asyncio
async def test_redis_stream_roundtrip():
    r = fakeredis.FakeAsyncRedis()
    q = RedisStreamQueue(r, "test:events", "g1", consumer="c1")
    got = []
    stop = asyncio.Event()

    async def handler(ev):
        got.append(ev["event_id"])
        if len(got) == 3:
            stop.set()

    for i in range(3):
        await q.publish({"event_id": f"e{i}"})
    await asyncio.wait_for(q.consume(handler, stop), timeout=5)
    assert got == ["e0", "e1", "e2"]
    assert await q.depth() == 0


@pytest.mark.asyncio
async def test_in_process_queue_survives_handler_error():
    q = InProcessQueue()
    got = []
    stop = asyncio.Event()

    async def handler(ev):
        if ev["event_id"] == "bad":
            raise RuntimeError("boom")
        got.append(ev["event_id"])

    task = asyncio.create_task(q.consume(handler, stop))
    for eid in ("a", "bad", "b"):
        await q.publish({"event_id": eid})
    await asyncio.wait_for(q.join(), timeout=2)
    stop.set()
    await task
    assert got == ["a", "b"]
