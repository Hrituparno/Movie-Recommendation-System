"""Phase-2 operations: prebuilt model, Redis outages, shared guest secret,
metrics and security headers."""

from dataclasses import replace

import fakeredis
import pytest

from recsys.bootstrap import build_recommender, model_fingerprint, save_model
from recsys.config import Settings
from recsys.data.synthetic import to_movielens_csv
from tests.conftest import _client, known_user


@pytest.fixture()
def tiny_settings(tmp_path, movies, interactions):
    ratings = tmp_path / "ratings.csv"
    to_movielens_csv(interactions[interactions["user_id"].astype(int) <= 80], ratings)
    return replace(Settings(), ratings_path=ratings, model_path=tmp_path / "model.pkl", redis_url="")


def test_prebuilt_model_round_trip(tiny_settings):
    path = save_model(tiny_settings)
    assert path.exists()
    loaded = build_recommender(tiny_settings)
    rebuilt = build_recommender(replace(tiny_settings, model_path=path.with_name("absent.pkl")))
    assert loaded.data_source == rebuilt.data_source
    uid = known_user(rebuilt)
    profile = rebuilt.index.base_profile(uid)
    assert [i.movie_id for i in loaded.recommend(profile, 10).items] == [
        i.movie_id for i in rebuilt.recommend(profile, 10).items
    ]
    assert loaded.catalog.search("toystory", 3) == rebuilt.catalog.search("toystory", 3)
    loaded.catalog.add_movie(10**7, "Brand New (2026)", ["Drama"])  # lock restored after unpickling


def test_stale_model_is_rebuilt_not_loaded(tiny_settings, caplog):
    save_model(tiny_settings)
    changed = replace(tiny_settings, positive_rating_threshold=3.0)
    assert model_fingerprint(changed) != model_fingerprint(tiny_settings)
    # weights and timeouts don't shape the stored model
    assert model_fingerprint(replace(tiny_settings, pipeline_timeout_ms=999)) == model_fingerprint(
        tiny_settings
    )
    with caplog.at_level("WARNING"):
        rec = build_recommender(changed)
    assert "stale" in caplog.text
    assert rec.index.positive_threshold == 3.0


def test_corrupt_model_file_falls_back_to_build(tiny_settings):
    tiny_settings.model_path.write_bytes(b"not a pickle")
    assert len(build_recommender(tiny_settings).catalog) > 60000


def test_redis_outage_degrades_but_keeps_serving(settings, shared_recommender):
    server = fakeredis.FakeServer()
    redis = fakeredis.FakeAsyncRedis(server=server)
    gen = _client(settings, shared_recommender, redis)
    client = next(gen)
    uid = known_user(shared_recommender)
    assert client.get("/v1/health").json()["redis"] == "ok"
    server.connected = False
    health = client.get("/v1/health")
    assert health.status_code == 200  # the host must not restart a serving instance
    assert health.json()["status"] == "degraded" and health.json()["redis"] == "down"
    r = client.get(f"/v1/recommendations/{uid}?limit=5")
    assert r.status_code == 200 and len(r.json()["items"]) == 5
    assert client.get("/v1/recommendations/brand-new?limit=5").status_code == 200
    ev = {"event_id": "x1", "user_id": "u", "movie_id": 1, "event_type": "view"}
    assert client.post("/v1/events", json=ev).status_code == 503  # writes refuse cleanly
    pref = client.put("/v1/users/u/preferences", json={"genres": ["Drama"]})
    assert pref.status_code == 503
    server.connected = True
    gen.close()


def test_guest_tokens_survive_restart_through_redis(settings, shared_recommender):
    server = fakeredis.FakeServer()
    demo = replace(settings, demo_mode=True, guest_secret="")
    first = _client(demo, shared_recommender, fakeredis.FakeAsyncRedis(server=server))
    c1 = next(first)
    guest = c1.post("/v1/guests").json()
    first.close()
    # a "restarted" app on the same Redis accepts the earlier token
    second = _client(demo, shared_recommender, fakeredis.FakeAsyncRedis(server=server))
    c2 = next(second)
    ev = {"event_id": "g1", "user_id": guest["user_id"], "movie_id": 1, "event_type": "view"}
    assert c2.post("/v1/events", json=ev, headers={"X-Guest-Token": guest["token"]}).status_code == 202
    second.close()


def test_metrics_endpoint(memory_client):
    uid = known_user(memory_client.app.state.container.recommender)
    memory_client.get(f"/v1/recommendations/{uid}?limit=5")
    memory_client.get(f"/v1/recommendations/{uid}?limit=5")
    memory_client.post(
        "/v1/events", json={"event_id": "m1", "user_id": "m", "movie_id": 1, "event_type": "view"}
    )
    body = memory_client.get("/metrics").text
    assert 'recsys_recommendations_total{source="personalized"} 2' in body
    assert "recsys_cache_hits_total 1" in body
    assert 'recsys_events_total{status="accepted",type="view"} 1' in body
    assert 'recsys_recommendation_latency_ms_bucket{le="+Inf"} 2' in body
    assert "recsys_pipeline_workers_busy" in body


def test_security_headers(memory_client):
    page = memory_client.get("/")
    csp = page.headers["Content-Security-Policy"]
    assert "frame-src https://www.youtube-nocookie.com" in csp and "object-src 'none'" in csp
    api = memory_client.get("/v1/health")
    assert api.headers["X-Content-Type-Options"] == "nosniff"
    assert "Content-Security-Policy" not in api.headers  # /docs and JSON keep their own needs


def test_unreachable_redis_at_start_falls_back_to_memory(settings, shared_recommender):
    server = fakeredis.FakeServer()
    server.connected = False
    gen = _client(settings, shared_recommender, fakeredis.FakeAsyncRedis(server=server))
    client = next(gen)
    health = client.get("/v1/health").json()
    assert health["redis"] == "unreachable_at_start" and health["queue"]["backend"] == "in_process"
    ev = {"event_id": "f1", "user_id": "u", "movie_id": 1, "event_type": "view"}
    assert client.post("/v1/events", json=ev).status_code == 202  # writes keep working
    gen.close()
