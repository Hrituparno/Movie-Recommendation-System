from recsys.domain import Source, UserProfile
from tests.conftest import known_user


def test_new_user_gets_cold_start_blend(shared_recommender):
    res = shared_recommender.recommend(UserProfile("brand-new"), limit=10)
    assert res.source is Source.COLD_START
    assert len(res.items) == 10
    assert all("trending" in it.breakdown for it in res.items)


def test_onboarding_genres_steer_cold_start(shared_recommender):
    cat = shared_recommender.catalog
    res = shared_recommender.recommend(UserProfile("u", onboarding_genres=["Horror"]), limit=10)
    assert res.source is Source.COLD_START
    horror = sum("Horror" in cat.meta(it.movie_id).genres for it in res.items)
    assert horror >= 8  # genre preference dominates the blend

    plain = shared_recommender.recommend(UserProfile("u2"), limit=10)
    assert [i.movie_id for i in plain.items] != [i.movie_id for i in res.items]


def test_cold_start_respects_genre_filter_and_exclusions(shared_recommender):
    first = shared_recommender.recommend(UserProfile("u3"), limit=5, genre="comedy")
    cat = shared_recommender.catalog
    assert all("Comedy" in cat.meta(i.movie_id).genres for i in first.items)
    skipped = {first.items[0].movie_id}
    again = shared_recommender.recommend(UserProfile("u3", skipped=skipped), limit=5, genre="comedy")
    assert first.items[0].movie_id not in {i.movie_id for i in again.items}


def test_cold_start_user_over_api(memory_client):
    r = memory_client.put("/v1/users/onboard-1/preferences", json={"genres": ["sci-fi", "bogus"]})
    assert r.status_code == 200
    assert r.json() == {"user_id": "onboard-1", "genres": ["Sci-Fi"], "ignored": ["bogus"]}
    body = memory_client.get("/v1/recommendations/onboard-1?limit=5").json()
    assert body["source"] == "cold_start"
    assert sum("Sci-Fi" in i["genres"] for i in body["items"]) >= 4


def test_cold_item_surfaces_through_content_route(recommender):
    """A newly added movie with zero interactions is retrieved by metadata
    similarity instead of being dropped."""
    cat = recommender.catalog
    uid = known_user(recommender)
    profile = recommender.index.base_profile(uid)
    # give the new title the exact genres of the user's most recent favourite
    fav = cat.meta(profile.recent_positive[-1])
    new_id = int(cat.movie_ids.max()) + 1
    cat.add_movie(new_id, f"Brand New Release ({fav.year or 2020})", list(fav.genres))

    assert recommender.index.popularity.shape[0] < len(cat)  # index has never seen it
    cands = recommender.generate_candidates(profile, None)
    by_id = {c.movie_id: c for c in cands}
    assert new_id in by_id
    assert by_id[new_id].route == "cold_item"
    assert by_id[new_id].similarity > 0

    scored = recommender.ranker.score(profile, cands)
    item = next(s for s in scored if s.movie_id == new_id)
    assert item.breakdown["rating_confidence"] > 0  # prior, not zero
    assert item.breakdown["similarity"] > 0


def test_cold_start_list_obeys_franchise_rules(shared_recommender):
    cat = shared_recommender.catalog
    for genres in ([], ["Fantasy"], ["Animation"], ["Action", "Adventure"]):
        res = shared_recommender.recommend(UserProfile("fr", onboarding_genres=genres), limit=20)
        keys = [cat.meta(i.movie_id).franchise for i in res.items]
        assert all(not a or a != b for a, b in zip(keys, keys[1:]))
        assert max((keys.count(k) for k in set(keys) if k), default=0) <= 2
