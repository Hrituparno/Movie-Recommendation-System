import time

from recsys.services.trending import ALL
from tests.conftest import known_user


def test_health(client):
    body = client.get("/v1/health").json()
    assert body["status"] == "ok"
    assert body["store"]["movies"] > 60000
    assert body["redis"] in {"ok", "not_configured"}
    assert body["queue"]["backend"] in {"in_process", "redis_streams"}


def test_personalized_response_shape(client):
    c = client.app.state.container
    uid = known_user(c.recommender)
    body = client.get(f"/v1/recommendations/{uid}?limit=10").json()
    assert body["source"] == "personalized"
    assert len(body["items"]) == 10
    seen = c.recommender.index.base_profiles[uid].seen
    for it in body["items"]:
        assert it["movie_id"] not in seen
        assert {"similarity", "recency", "rating_confidence", "genre_affinity"} <= it["breakdown"].keys()
    scores = [i["score"] for i in body["items"]]
    assert scores[0] == max(scores)
    lat = body["latency"]
    assert lat["cache_hit"] is False and lat["candidates"] <= 100 and lat["total_ms"] > 0


def test_genre_filter(client):
    c = client.app.state.container
    uid = known_user(c.recommender)
    body = client.get(f"/v1/recommendations/{uid}?limit=5&genre=drama").json()
    assert body["genre"] == "Drama"
    assert all("Drama" in i["genres"] for i in body["items"])
    assert client.get(f"/v1/recommendations/{uid}?genre=notagenre").status_code == 422
    assert client.get(f"/v1/recommendations/{uid}?limit=0").status_code == 422


def _slow_rank(*args, **kwargs):
    time.sleep(0.3)
    raise AssertionError("should have been abandoned by the timeout")


def test_ranker_timeout_returns_fallback_trending(client, monkeypatch):
    c = client.app.state.container
    uid = known_user(c.recommender)
    monkeypatch.setattr(c.recommender, "rank", _slow_rank)
    t = time.perf_counter()
    r = client.get(f"/v1/recommendations/{uid}?limit=5&genre=comedy")
    elapsed_ms = (time.perf_counter() - t) * 1000
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "fallback_trending"
    assert body["latency"]["timed_out"] is True
    assert elapsed_ms < 250  # did not wait for the 300 ms ranker
    assert len(body["items"]) == 5
    assert all("Comedy" in i["genres"] for i in body["items"])
    trending_comedy = c.recommender.trending.lists()["Comedy"]
    assert all(i["movie_id"] in trending_comedy for i in body["items"])
    # fallback responses are not cached: next call (ranker restored) is personalised
    monkeypatch.undo()
    assert client.get(f"/v1/recommendations/{uid}?limit=5&genre=comedy").json()["source"] == "personalized"


def test_ranker_error_returns_fallback_not_500(memory_client, monkeypatch):
    c = memory_client.app.state.container
    uid = known_user(c.recommender)

    def boom(*a, **k):
        raise RuntimeError("model blew up")

    monkeypatch.setattr(c.recommender, "rank", boom)
    r = memory_client.get(f"/v1/recommendations/{uid}?limit=5")
    assert r.status_code == 200
    assert r.json()["source"] == "fallback_trending"


def test_fallback_uses_cached_trending_lists(client, monkeypatch):
    """The fallback reads trending lists that were published to the cache at
    startup, so it does not depend on the (possibly broken) model process."""
    c = client.app.state.container
    uid = known_user(c.recommender)
    cached = client.portal.call(c.cache.get_json, "trending:__all__")
    assert cached == c.recommender.trending.lists()[ALL]
    monkeypatch.setattr(c.recommender, "rank", _slow_rank)
    monkeypatch.setattr(c.recommender.trending, "top", lambda *a, **k: [])  # local path unavailable
    body = client.get(f"/v1/recommendations/{uid}?limit=5").json()
    assert body["source"] == "fallback_trending"
    assert len(body["items"]) == 5
    assert all(i["movie_id"] in cached for i in body["items"])
