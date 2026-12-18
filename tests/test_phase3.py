"""Phase 3: ALS retriever, explanations, text features, TMDB collections and
metadata, tuning."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from recsys.bootstrap import attach_metadata, build_index, model_fingerprint
from recsys.data.loader import load_movies, load_tags, load_tmdb
from recsys.domain import ScoredItem, UserProfile
from recsys.services.diversity import mmr_rerank
from recsys.services.recommender import Recommender
from recsys.services.trailers import TrailerService
from recsys.store.als import FoldIn, train_als
from recsys.store.catalog import Catalog
from scripts import fetch_tmdb
from tests.conftest import known_user

# ---------------------------------------------------------------- ALS


def test_als_learns_co_preference():
    # two taste groups: items 0-2 together, items 3-5 together
    rows, cols = [], []
    for u in range(40):
        group = range(0, 3) if u < 20 else range(3, 6)
        for i in group:
            if (u + i) % 3:  # each user misses one item of their group
                rows.append(u)
                cols.append(i)
    x = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(40, 6))
    v = train_als(x, factors=2, iterations=15)  # rank of the true structure
    fold = FoldIn(v)
    u = fold.user_vector([0, 1], np.ones(2))
    scores = v @ u
    assert scores[2] > max(scores[3:])  # the missing item of the same group wins


def test_pipeline_uses_als_route_and_explains(shared_recommender):
    uid = known_user(shared_recommender)
    profile = shared_recommender.index.base_profile(uid)
    cands = shared_recommender.generate_candidates(profile, None)
    routes = {c.route for c in cands}
    assert {"cooccurrence", "als", "content"} <= routes
    liked = set(profile.recent_positive)
    explained = [c for c in cands if c.because is not None]
    assert len(explained) >= len(cands) // 2
    assert all(c.because in liked and c.because != c.movie_id for c in explained)


def test_guest_after_one_rating_gets_als_candidates(shared_recommender):
    movie = int(shared_recommender.index.popularity.argmax())
    profile = UserProfile("g", seen={int(shared_recommender.catalog.movie_ids[movie])})
    profile.recent_positive = [int(shared_recommender.catalog.movie_ids[movie])]
    res = shared_recommender.recommend(profile, 10)
    assert res.source.value == "personalized" and len(res.items) == 10


def test_als_can_be_disabled(movies, interactions, settings):
    s = replace(settings, als_factors=0)
    catalog = Catalog(movies)
    rec = Recommender(catalog, build_index(s, catalog, interactions), s)
    assert rec.index.fold_in is None
    uid = known_user(rec)
    cands = rec.generate_candidates(rec.index.base_profile(uid), None)
    assert cands and all(c.route != "als" for c in cands)


def test_api_returns_because(memory_client):
    c = memory_client.app.state.container
    uid = known_user(c.recommender)
    items = memory_client.get(f"/v1/recommendations/{uid}?limit=10").json()["items"]
    with_reason = [i for i in items if i.get("because")]
    assert with_reason
    assert {"movie_id", "title"} <= with_reason[0]["because"].keys()
    # served from cache, the reason survives
    again = memory_client.get(f"/v1/recommendations/{uid}?limit=10").json()
    assert again["latency"]["cache_hit"] and again["items"][0].get("because") == items[0].get("because")


# --------------------------------------------------------- text + collections


@pytest.fixture(scope="module")
def small_catalog(settings):
    m = load_movies(settings.movies_path)
    return m[m["movieId"].isin([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2355, 3114, 78499])].reset_index(drop=True)


def test_text_features_change_content_similarity(small_catalog):
    plain = Catalog(small_catalog)
    tagged = Catalog(small_catalog)
    toy = "pixar animation toys friendship buddy sequel"
    docs = {1: toy, 3114: toy, 78499: toy, 2: "jungle board game adventure", 5: "wedding comedy father"}
    for m in (3, 4, 6, 7, 8, 9, 10, 2355):  # enough documents for the SVD
        docs[m] = f"filler words movie {m} drama story plot"
    tagged.attach_metadata(text=docs, text_weight=0.5, text_dims=4)
    assert tagged.text_coverage >= 5
    i, j = tagged.index[1], tagged.index[3114]
    k = tagged.index[2]
    assert tagged.embeddings[i] @ tagged.embeddings[j] > tagged.embeddings[i] @ tagged.embeddings[k]
    assert tagged.embeddings.shape[1] == plain.embeddings.shape[1] + 4


def test_tmdb_collection_counts_as_one_franchise(small_catalog):
    cat = Catalog(small_catalog)
    # 2355 (A Bug's Life) is not a Toy Story title; pretend TMDB says same series
    cat.attach_metadata(collections={1: 10194, 2355: 10194})
    items = [ScoredItem(1, 0.9), ScoredItem(2355, 0.89), ScoredItem(5, 0.1)]
    out = [i.movie_id for i in mmr_rerank(items, cat, k=3, lambda_=0.99)]
    assert out == [1, 5, 2355]  # never back to back


def test_tags_and_tmdb_files_load(tmp_path):
    (tmp_path / "tags.csv").write_text(
        "userId,movieId,tag,timestamp\n1,1,Pixar,1\n2,1, toys ,2\n3,2,game,3\n"
    )
    assert load_tags(tmp_path / "tags.csv") == {1: "pixar toys", 2: "game"}
    assert load_tags(tmp_path / "missing.csv") == {}
    assert load_tmdb(tmp_path / "missing.csv").empty


def test_metadata_feeds_fingerprint(tmp_path, settings):
    s = replace(settings, tags_path=tmp_path / "tags.csv", tmdb_path=tmp_path / "tmdb.csv")
    before = model_fingerprint(s)
    (tmp_path / "tags.csv").write_text("userId,movieId,tag,timestamp\n1,1,pixar,1\n")
    assert model_fingerprint(s) != before
    assert model_fingerprint(replace(s, content_text_weight=0.3)) != model_fingerprint(s)


# ------------------------------------------------------------------ TMDB


def test_fetch_tmdb_writes_metadata(tmp_path, settings):
    links = tmp_path / "links.csv"
    links.write_text("movieId,imdbId,tmdbId\n1,114709,862\n2,113497,8844\n3,113228,\n")
    s = replace(settings, links_path=links, tmdb_path=tmp_path / "tmdb.csv", tmdb_api_key="k")

    def fake(key, tmdb_id):
        if tmdb_id == 8844:
            return None  # 404
        return {
            "belongs_to_collection": {"id": 10194},
            "overview": "A cowboy doll\nis threatened.",
            "poster_path": "/p.jpg",
            "videos": {"results": [{"site": "YouTube", "type": "Trailer", "key": "yt1", "official": True}]},
        }

    assert fetch_tmdb.run(s, workers=2, fetch=fake) == 1
    df = load_tmdb(s.tmdb_path)
    row = df.iloc[0]
    assert (row.movieId, int(row.collection_id), row.youtube_key) == (1, 10194, "yt1")
    assert row.overview == "A cowboy doll is threatened."
    # no key -> nothing fetched, nothing written
    assert fetch_tmdb.run(replace(s, tmdb_api_key="", tmdb_path=tmp_path / "x.csv"), fetch=fake) == 0
    assert not (tmp_path / "x.csv").exists()


def test_prefetched_trailers_need_no_key(shared_recommender):
    svc = TrailerService(shared_recommender.catalog, {}, tmdb_api_key="", prefetched={1: ("yt1", "/p.jpg")})
    info = svc.get(1)
    assert info.youtube_id == "yt1" and info.poster_url.endswith("/p.jpg") and info.source == "tmdb"
    assert svc.tmdb_enabled
    assert svc.get(2).youtube_id is None  # not prefetched, no key -> YouTube search


def test_attach_metadata_from_files(tmp_path, settings, movies):
    (tmp_path / "tags.csv").write_text(
        "userId,movieId,tag,timestamp\n"
        + "".join(f"{u},{m},tag{m % 7} common,1\n" for u in range(3) for m in range(1, 200))
    )
    pd.DataFrame(
        {
            "movieId": [1, 3114],
            "collection_id": [10194, 10194],
            "overview": ["toys", "toys again"],
            "poster_path": ["", ""],
            "youtube_key": ["", ""],
        }
    ).to_csv(tmp_path / "tmdb.csv", index=False)
    s = replace(
        settings,
        tags_path=tmp_path / "tags.csv",
        tmdb_path=tmp_path / "tmdb.csv",
        content_text_weight=0.2,
        content_text_dims=4,
    )
    cat = Catalog(movies)
    attach_metadata(s, cat)
    assert cat.text_coverage > 0
    assert cat.collections[cat.index[1]] == cat.collections[cat.index[3114]] == 10194


# ------------------------------------------------------------------ tuning


def test_tune_runs_and_reports(capsys):
    from eval import tune

    out = tune.main(["--synthetic-users", "200", "--samples", "2"])
    assert set(out["test"]) == {"Default settings", "Tuned on validation"}
    assert abs(sum(out["best"]["weights"].values()) - 1.0) < 0.01
    printed = capsys.readouterr().out
    assert "RECSYS_W_SIMILARITY=" in printed and "held-out test split" in printed
