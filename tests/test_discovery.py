"""More like this, mood filters and the stats used by the "How it works" page."""

from __future__ import annotations

import numpy as np

from recsys.services.discovery import MOODS, mood_mask, similar


def test_similar_excludes_itself_caps_series_and_is_sorted(shared_recommender):
    rec = shared_recommender
    out = similar(rec.catalog, rec.index, 1, k=12)
    assert out and all(m != 1 for m, _s, _r in out)
    scores = [s for _m, s, _r in out]
    assert scores == sorted(scores, reverse=True)
    assert {r for _m, _s, r in out} <= {"watched_together", "similar_content"}
    series = [rec.catalog.meta(m).franchise for m, _s, _r in out]
    keyed = [s for s in series if s]
    assert all(keyed.count(s) <= 2 for s in keyed)
    assert similar(rec.catalog, rec.index, 999_999_999) == []


def test_mood_mask_follows_its_genre_recipe(shared_recommender):
    cat = shared_recommender.catalog
    mood = MOODS["feel_good"]
    mask = mood_mask(cat, mood)
    assert mask.dtype == bool and mask.shape == (len(cat),) and mask.any()
    for r in np.flatnonzero(mask)[:200]:
        genres = set(cat.meta(int(cat.movie_ids[r])).genres)
        assert genres & set(mood.any_of) and not genres & set(mood.none_of)


def test_mood_filtered_recommendations(memory_client):
    for user in ("1", "brand-new-visitor"):
        body = memory_client.get(f"/v1/recommendations/{user}?limit=8&mood=family").json()
        assert body["mood"] == "family" and len(body["items"]) == 8
        for it in body["items"]:
            g = set(it["genres"])
            assert g & {"Children", "Animation"} and not g & {"Horror", "Crime", "Film-Noir", "War"}
        assert len({it["movie_id"] for it in body["items"]}) == 8
    assert memory_client.get("/v1/recommendations/1?mood=sleepy").status_code == 422
    moods = memory_client.get("/v1/moods").json()
    assert {m["key"] for m in moods} == set(MOODS) and all(m["label"] and m["genres"] for m in moods)


def test_similar_and_detail_endpoints(memory_client):
    sim = memory_client.get("/v1/movies/1/similar?limit=6").json()
    assert 1 <= len(sim) <= 6 and all(s["movie_id"] != 1 and s["title"] for s in sim)
    assert memory_client.get("/v1/movies/999999999/similar").status_code == 404
    c = memory_client.app.state.container
    uid = next(iter(c.recommender.index.base_profiles))
    seen = c.recommender.index.base_profiles[uid].seen
    hidden = memory_client.get(f"/v1/movies/1/similar?limit=30&user_id={uid}").json()
    assert not {s["movie_id"] for s in hidden} & seen
    detail = memory_client.get("/v1/movies/1").json()
    assert "overview" in detail  # None without TMDB data


def test_stats_reports_model_eval_and_live_traffic(memory_client):
    memory_client.get("/v1/recommendations/1?limit=5")
    body = memory_client.get("/v1/stats").json()
    assert body["model"]["movies"] > 0 and body["model"]["candidate_pool"] > 0
    assert set(body["model"]["ranker_weights"]) == {
        "similarity",
        "recency",
        "rating_confidence",
        "genre_affinity",
    }
    assert body["evaluation"]["results"]["Two-stage + diversity re-rank"]["recall@20"] > 0
    live = body["live"]
    assert live["requests"] >= 1 and live["latency_ms"]["p95_at_most"] is not None
