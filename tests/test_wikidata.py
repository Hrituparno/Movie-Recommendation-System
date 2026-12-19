"""Keyless trailers from Wikidata: only real trailers are kept, never full films."""

from __future__ import annotations

import csv
from dataclasses import replace

from recsys.config import Settings
from recsys.data.loader import load_wikidata_trailers
from recsys.services.trailers import TrailerService
from scripts import fetch_wikidata
from scripts.fetch_wikidata import ENGLISH, PREFERRED, TRAILER_ROLE, pick_trailers

NORMAL = "http://wikiba.se/ontology#NormalRank"
GERMAN = "http://www.wikidata.org/entity/Q188"


def row(imdb, yt, role=None, title=None, dur=None, lang=None, rank=NORMAL):
    r = {"imdb": {"value": imdb}, "yt": {"value": yt}, "rank": {"value": rank}}
    for k, v in (("role", role), ("title", title), ("dur", dur), ("lang", lang)):
        if v is not None:
            r[k] = {"value": str(v)}
    return r


def test_full_films_are_never_used_as_trailers():
    rows = [
        # Wikidata often lists the whole film: long duration, or "full movie" in the title
        row("tt0000001", "AAAAAAAAAAA", title="Toy Story", dur=4865),
        row("tt0000002", "BBBBBBBBBBB", title="Night of the Living Dead FULL MOVIE trailer", dur=120),
        # a trailer role does not rescue a 2-hour video
        row("tt0000003", "CCCCCCCCCCC", role=TRAILER_ROLE, dur=7200),
        # no trailer evidence at all
        row("tt0000004", "DDDDDDDDDDD", title="Behind the scenes", dur=200),
    ]
    assert pick_trailers(rows) == {}


def test_long_duration_on_another_row_of_the_same_statement_excludes_it():
    rows = [
        row("tt0000005", "EEEEEEEEEEE", role=TRAILER_ROLE),
        row("tt0000005", "EEEEEEEEEEE", title="Some film", dur=5400),
    ]
    assert pick_trailers(rows) == {}


def test_prefers_trailer_role_english_preferred_and_official():
    rows = [
        row("tt0000006", "title_only1", title="Film - Teaser", dur=60),
        row("tt0000006", "german_role", role=TRAILER_ROLE, lang=GERMAN, dur=120),
        row("tt0000006", "english_rol", role=TRAILER_ROLE, lang=ENGLISH, dur=130),
        row("tt0000007", "plain_trail", role=TRAILER_ROLE, title="Trailer"),
        row("tt0000007", "official_tr", role=TRAILER_ROLE, title="Official Trailer"),
        row("tt0000007", "preferred_t", role=TRAILER_ROLE, title="Trailer", rank=PREFERRED),
    ]
    assert pick_trailers(rows) == {"tt0000006": "english_rol", "tt0000007": "preferred_t"}


def test_bad_ids_are_skipped():
    rows = [
        row("nm0000001", "AAAAAAAAAAA", role=TRAILER_ROLE),  # a person, not a film
        row("tt0000008", "not-an-id", role=TRAILER_ROLE),
    ]
    assert pick_trailers(rows) == {}


def _settings(tmp_path, **kw) -> Settings:
    links = tmp_path / "links.csv"
    links.write_text("movieId,imdbId,tmdbId\n1,114709,862\n2,113497,8844\n3,,\n")
    return replace(Settings(), links_path=links, wikidata_path=tmp_path / "wikidata_trailers.csv", **kw)


def test_run_matches_movielens_by_imdb_id(tmp_path):
    s = _settings(tmp_path)
    rows = [
        row("tt0114709", "toystory_tr", role=TRAILER_ROLE, dur=150),
        row("tt9999999", "not_in_ml__", role=TRAILER_ROLE),
    ]
    assert fetch_wikidata.run(s, fetch=lambda: rows) == 1
    with s.wikidata_path.open() as f:
        assert list(csv.reader(f)) == [["movieId", "youtube_key"], ["1", "toystory_tr"]]
    assert load_wikidata_trailers(s.wikidata_path) == {1: "toystory_tr"}


def test_run_is_soft_when_wikidata_is_down_or_disabled(tmp_path):
    s = _settings(tmp_path)
    assert fetch_wikidata.run(s, fetch=lambda: []) == 0
    assert not s.wikidata_path.exists()
    off = _settings(tmp_path, wikidata_trailers=False)
    assert fetch_wikidata.run(off, fetch=lambda: 1 / 0) == 0  # never even queries
    assert load_wikidata_trailers(tmp_path / "missing.csv") == {}


def test_service_uses_wikidata_after_tmdb(shared_recommender):
    svc = TrailerService(
        shared_recommender.catalog, {}, prefetched={2: ("tmdb_key", "")}, wikidata={1: "wiki1", 2: "wiki2"}
    )
    assert svc.mode == "tmdb"
    one = svc.get(1)
    assert one.youtube_id == "wiki1" and one.source == "wikidata"
    two = svc.get(2)
    assert two.youtube_id == "tmdb_key" and two.source == "tmdb"  # TMDB wins when it has one
    assert svc.get(3).source == "search"
    only_wiki = TrailerService(shared_recommender.catalog, {}, wikidata={1: "wiki1"})
    assert only_wiki.mode == "wikidata"
    assert TrailerService(shared_recommender.catalog, {}).mode == "youtube_search"


def test_api_serves_wikidata_trailers(memory_client):
    c = memory_client.app.state.container
    c.trailers.wikidata = {1: "wikiTrailer"}
    c.trailers._cache.clear()
    try:
        t = memory_client.get("/v1/movies/1").json()["trailer"]
        assert t["source"] == "wikidata" and t["youtube_id"] == "wikiTrailer"
        assert memory_client.get("/v1/health").json()["store"]["trailers"] == "wikidata"
    finally:
        c.trailers.wikidata = {}
        c.trailers._cache.clear()
