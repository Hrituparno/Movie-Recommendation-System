import pandas as pd
import pytest

from recsys.data.loader import franchise_key, load_movies
from recsys.domain import ScoredItem
from recsys.services.diversity import enforce_no_consecutive, mmr_rerank
from recsys.store.catalog import Catalog


@pytest.mark.parametrize(
    "title,key",
    [
        ("Toy Story 2 (1999)", "toy story"),
        ("Toy Story (1995)", "toy story"),
        ("Harry Potter and the Goblet of Fire (2005)", "harry potter"),
        ("Star Wars: Episode V - The Empire Strikes Back (1980)", "star wars"),
        ("Godfather: Part II, The (1974)", "godfather"),
        ("Rocky III (1982)", "rocky"),
        ("Beauty and the Beast (1991)", "beauty and the beast"),
    ],
)
def test_franchise_key(title, key):
    assert franchise_key(title) == key


@pytest.fixture(scope="module")
def mini_catalog(settings) -> Catalog:
    movies = load_movies(settings.movies_path)
    wanted = [
        "Toy Story (1995)",
        "Toy Story 2 (1999)",
        "Toy Story 3 (2010)",
        "Harry Potter and the Chamber of Secrets (2002)",
        "Harry Potter and the Prisoner of Azkaban (2004)",
        "Harry Potter and the Goblet of Fire (2005)",
        "Shrek (2001)",
        "Finding Nemo (2003)",
        "Monsters, Inc. (2001)",
        "Up (2009)",
        "Ratatouille (2007)",
        "Cars (2006)",
    ]
    sub = movies[movies["title"].isin(wanted)]
    assert len(sub) == len(wanted)
    return Catalog(sub)


def _items(cat: Catalog, titles_scores: list[tuple[str, float]]) -> list[ScoredItem]:
    ids = {t: int(m) for t, m in zip(cat.titles, cat.movie_ids)}
    return [ScoredItem(ids[t], s, {}) for t, s in titles_scores]


def test_no_consecutive_same_franchise_and_cap(mini_catalog):
    # relevance alone would put all three Toy Story and Harry Potter films on top
    items = _items(
        mini_catalog,
        [
            ("Toy Story (1995)", 0.99),
            ("Toy Story 2 (1999)", 0.98),
            ("Toy Story 3 (2010)", 0.97),
            ("Harry Potter and the Chamber of Secrets (2002)", 0.96),
            ("Harry Potter and the Prisoner of Azkaban (2004)", 0.95),
            ("Harry Potter and the Goblet of Fire (2005)", 0.94),
            ("Shrek (2001)", 0.60),
            ("Finding Nemo (2003)", 0.59),
            ("Up (2009)", 0.58),
            ("Monsters, Inc. (2001)", 0.57),
        ],
    )
    out = mmr_rerank(items, mini_catalog, k=8, lambda_=0.75, max_per_franchise=2)
    keys = [mini_catalog.meta(i.movie_id).franchise for i in out]
    assert len(out) == 8
    assert all(a != b for a, b in zip(keys, keys[1:])), keys
    assert keys.count("toy story") <= 2 and keys.count("harry potter") <= 2
    assert out[0].movie_id == items[0].movie_id  # most relevant still first


def test_cap_relaxes_but_adjacency_rule_never_does(mini_catalog):
    items = _items(
        mini_catalog,
        [
            ("Toy Story (1995)", 0.9),
            ("Toy Story 2 (1999)", 0.8),
            ("Toy Story 3 (2010)", 0.7),
            ("Cars (2006)", 0.5),
            ("Up (2009)", 0.4),
        ],
    )
    out = mmr_rerank(items, mini_catalog, k=5, max_per_franchise=1)
    keys = [mini_catalog.meta(i.movie_id).franchise for i in out]
    # cap of 1 is relaxed to fill the list (two Toy Story films), but the third
    # can only follow another Toy Story film, so it is left out
    assert keys == ["toy story", "cars", "up", "toy story"]
    assert all(a != b for a, b in zip(keys, keys[1:]))


def test_near_duplicate_titles_without_franchise_match(settings):
    movies = pd.DataFrame(
        {
            "movieId": [1, 2, 3],
            "title": ["Night Train Mystery (2001)", "Night Train Mystery Returns (2003)", "Calm Sea (2002)"],
            "genres": ["Mystery", "Mystery", "Drama"],
        }
    )
    tmp = settings.movies_path.parent.parent / ".pytest_movies.csv"
    movies.to_csv(tmp, index=False)
    try:
        cat = Catalog(load_movies(tmp))
    finally:
        tmp.unlink()
    assert cat.meta(1).franchise != cat.meta(2).franchise  # heuristic misses it
    out = mmr_rerank([ScoredItem(1, 0.9), ScoredItem(2, 0.89), ScoredItem(3, 0.1)], cat, k=3)
    assert [i.movie_id for i in out] == [1, 3, 2]


def test_enforce_no_consecutive(mini_catalog):
    items = _items(
        mini_catalog,
        [("Toy Story (1995)", 1), ("Toy Story 2 (1999)", 1), ("Shrek (2001)", 1), ("Toy Story 3 (2010)", 1)],
    )
    out = enforce_no_consecutive(items, mini_catalog)
    keys = [mini_catalog.meta(i.movie_id).franchise for i in out]
    # Shrek is pulled forward; the third Toy Story has no partner left and is dropped
    assert keys == ["toy story", "shrek", "toy story"]


def test_api_results_never_repeat_franchise_back_to_back(memory_client):
    c = memory_client.app.state.container
    cat = c.recommender.catalog
    for uid in list(c.recommender.index.base_profiles)[:40]:
        body = memory_client.get(f"/v1/recommendations/{uid}?limit=20").json()
        keys = [cat.meta(i["movie_id"]).franchise for i in body["items"]]
        assert all(not a or a != b for a, b in zip(keys, keys[1:])), (uid, keys)
