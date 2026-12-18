import io
import zipfile
from dataclasses import replace

from recsys.config import Settings
from recsys.data.loader import load_links
from recsys.services.trailers import TrailerService
from scripts.fetch_movielens import extract
from tests.conftest import known_user


def test_demo_page_served(memory_client):
    r = memory_client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "/v1/recommendations/" in r.text


def test_title_search(memory_client):
    res = memory_client.get("/v1/movies/search?q=toy story&limit=5").json()
    titles = [m["title"] for m in res]
    assert "Toy Story (1995)" in titles
    assert all("toy" in t.lower() or "story" in t.lower() for t in titles)
    assert memory_client.get("/v1/movies/search?q=%23%23%23").json() == []
    assert memory_client.get("/v1/movies/search").status_code == 422


def test_movie_detail_without_tmdb_falls_back_to_youtube_search(memory_client):
    body = memory_client.get("/v1/movies/1").json()
    assert body["title"] == "Toy Story (1995)" and body["year"] == 1995
    t = body["trailer"]
    assert t["source"] == "search" and t["youtube_id"] is None
    assert t["youtube_search_url"].startswith("https://www.youtube.com/results?search_query=Toy+Story+1995")
    assert memory_client.get("/v1/movies/999999999").status_code == 404


def test_user_profile_and_demo_users(memory_client):
    c = memory_client.app.state.container
    uid = known_user(c.recommender)
    p = memory_client.get(f"/v1/users/{uid}/profile").json()
    assert p["is_new"] is False and p["recent_likes"] and p["seen_count"] > 0
    assert memory_client.get("/v1/users/nobody-yet/profile").json()["is_new"] is True
    users = memory_client.get("/v1/demo/users?limit=4").json()
    assert len(users) == 4 and all(u in c.recommender.index.base_profiles for u in users)
    health = memory_client.get("/v1/health").json()
    assert health["store"]["trailers"] == "youtube_search"


def test_trailer_pick_prefers_official_youtube_trailer(shared_recommender):
    videos = [
        {"site": "Vimeo", "type": "Trailer", "key": "v1", "official": True},
        {"site": "YouTube", "type": "Clip", "key": "clip", "official": True},
        {"site": "YouTube", "type": "Trailer", "key": "fan", "official": False},
        {"site": "YouTube", "type": "Trailer", "key": "official", "official": True},
    ]
    assert TrailerService._pick_trailer(videos) == "official"
    assert TrailerService._pick_trailer([]) is None


def test_trailer_uses_tmdb_when_key_set(shared_recommender, monkeypatch):
    svc = TrailerService(shared_recommender.catalog, {1: (114709, 862)}, tmdb_api_key="k")
    calls = []

    def fake(path, **params):
        calls.append(path)
        return {
            "poster_path": "/p.jpg",
            "videos": {"results": [{"site": "YouTube", "type": "Trailer", "key": "abc"}]},
        }

    monkeypatch.setattr(svc, "_tmdb", fake)
    info = svc.get(1)
    assert info.youtube_id == "abc" and info.source == "tmdb"
    assert info.poster_url.endswith("/p.jpg")
    assert info.imdb_url == "https://www.imdb.com/title/tt0114709/"
    svc.get(1)
    assert calls == ["/movie/862"]  # cached


def test_trailer_network_failure_degrades_to_search(shared_recommender, monkeypatch):
    svc = TrailerService(shared_recommender.catalog, {}, tmdb_api_key="k")
    monkeypatch.setattr(svc, "_tmdb", lambda path, **p: None)
    info = svc.get(1)
    assert info.source == "search" and info.youtube_id is None


def test_fetch_movielens_extracts_ratings_and_links(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("ml-latest-small/ratings.csv", "userId,movieId,rating,timestamp\n1,1,4.0,964982703\n")
        zf.writestr("ml-latest-small/links.csv", "movieId,imdbId,tmdbId\n1,0114709,862\n2,0113497,\n")
        zf.writestr("ml-latest-small/README.txt", "x")
    s = replace(Settings(), ratings_path=tmp_path / "ratings.csv", links_path=tmp_path / "links.csv")
    written = extract(buf.getvalue(), s)
    assert sorted(p.name for p in written) == ["links.csv", "ratings.csv"]
    assert load_links(s.links_path) == {1: (114709, 862), 2: (113497, None)}
