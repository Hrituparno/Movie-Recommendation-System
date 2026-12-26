"""Regression tests for the December audit: posters through /img (TMDB is
blocked on some networks), several trailers per film, HEAD and favicon."""

from __future__ import annotations

import asyncio

import pytest

from recsys.api.posters import PosterProxy, PosterUnavailable, valid
from recsys.services.trailers import MAX_TRAILERS, TrailerService
from scripts.fetch_tmdb import to_row

JPEG = b"\xff\xd8\xff" + b"x" * 500


def test_head_requests_and_favicon(memory_client):
    assert memory_client.head("/").status_code == 200
    assert memory_client.head("/v1/health").status_code == 200
    fav = memory_client.get("/favicon.ico")
    assert fav.status_code == 200 and fav.headers["content-type"].startswith("image/svg+xml")


def test_pick_trailers_orders_dedupes_and_skips_featurettes():
    videos = [
        {"site": "YouTube", "type": "Featurette", "key": "bts", "official": True},
        {"site": "YouTube", "type": "Teaser", "key": "teaser", "official": True},
        {"site": "YouTube", "type": "Trailer", "key": "fan", "official": False},
        {"site": "Vimeo", "type": "Trailer", "key": "vimeo", "official": True},
        {"site": "YouTube", "type": "Trailer", "key": "main", "official": True},
        {"site": "YouTube", "type": "Trailer", "key": "main", "official": True},
        {"site": "YouTube", "type": "Trailer", "key": "hindi", "official": True, "iso_639_1": "hi"},
    ]
    assert TrailerService._pick_trailers(videos) == ["main", "hindi", "fan", "teaser"][:MAX_TRAILERS]
    assert TrailerService._pick_trailer(videos) == "main"
    assert to_row(1, {"videos": {"results": videos}})["youtube_key"] == "main hindi fan teaser"


def test_service_returns_alternates_and_proxied_posters(shared_recommender):
    cat = shared_recommender.catalog
    svc = TrailerService(
        cat, {}, prefetched={1: ("a b c", "/p1.jpg"), 2: ("solo", "")}, wikidata={1: "w", 3: "w3"}
    )
    one = svc.get(1)
    assert one.youtube_id == "a" and one.alternates == ["b", "c", "w"] and one.source == "tmdb"
    assert one.poster_url == "/img/w342/p1.jpg"
    two = svc.get(2)
    assert two.youtube_id == "solo" and two.alternates == [] and two.poster_url is None
    three = svc.get(3)
    assert three.youtube_id == "w3" and three.source == "wikidata" and three.alternates == []
    direct = TrailerService(cat, {}, prefetched={1: ("a", "/p1.jpg")}, proxy_posters=False)
    assert direct.get(1).poster_url == "https://image.tmdb.org/t/p/w342/p1.jpg"


def test_poster_name_validation():
    assert valid("w342", "uXDfjJbdP4ijW5hWSBrPrlKpxab.jpg")
    for size, name in (
        ("w342", "../etc/passwd"),
        ("original", "a1b2c3.jpg"),
        ("w342", "x.svg"),
        ("w342", "a b.jpg"),
    ):
        assert not valid(size, name)


def test_poster_proxy_caches_dedupes_and_bounds_memory():
    calls: list[str] = []

    def fetch(url: str):
        calls.append(url)
        if url.endswith("/gone.jpg"):
            return 404, b"", ""
        if url.endswith("/flaky.jpg"):
            raise OSError("network down")
        return 200, JPEG, "image/jpeg"

    async def go():
        proxy = PosterProxy(fetch=fetch, max_bytes=8 * len(JPEG) * 8)
        got = await asyncio.gather(*(proxy.get("w342", "same.jpg") for _ in range(5)))
        assert all(g == (JPEG, "image/jpeg") for g in got)
        assert calls == ["https://image.tmdb.org/t/p/w342/same.jpg"]  # one fetch for 5 waiters
        assert await proxy.get("w342", "same.jpg") == (JPEG, "image/jpeg") and len(calls) == 1
        assert await proxy.get("w342", "gone.jpg") is None
        assert await proxy.get("w342", "gone.jpg") is None and len(calls) == 2  # misses are remembered
        with pytest.raises(PosterUnavailable):
            await proxy.get("w342", "flaky.jpg")
        for i in range(200):
            await proxy.get("w185", f"p{i:04d}.jpg")
        assert proxy._bytes <= proxy._max_bytes

    asyncio.run(go())


def test_img_route(memory_client):
    def fetch(url: str):
        if url.endswith("/missing.jpg"):
            return 404, b"", ""
        if url.endswith("/down.jpg"):
            raise OSError("unreachable")
        return 200, JPEG, "image/jpeg"

    memory_client.app.state.posters = PosterProxy(fetch=fetch)
    ok = memory_client.get("/img/w342/abc123.jpg")
    assert ok.status_code == 200 and ok.content == JPEG and ok.headers["content-type"] == "image/jpeg"
    assert "max-age=2592000" in ok.headers["cache-control"]
    assert memory_client.get("/img/w342/missing.jpg").status_code == 404
    assert memory_client.get("/img/w342/down.jpg").status_code == 502
    assert memory_client.get("/img/original/abc123.jpg").status_code == 404
    assert memory_client.get("/img/w342/abc..jpg").status_code == 404


def test_page_allows_youtube_player_api(memory_client):
    csp = memory_client.get("/").headers["content-security-policy"]
    assert "https://www.youtube.com" in csp.split("script-src", 1)[1].split(";", 1)[0]
    assert "https://www.youtube-nocookie.com" in csp
