"""Trailer and poster lookup.

Order of preference for a movie's trailer:
  1. TMDB ``/movie/{id}/videos`` (needs ``RECSYS_TMDB_API_KEY``) -> a YouTube
     video id the demo page can embed with youtube-nocookie.com;
  2. a trailer listed on Wikidata (``data/wikidata_trailers.csv``, fetched at
     build time with no key; only videos marked as trailers are kept);
  3. otherwise a YouTube *search* link for "<title> <year> trailer", which
     always works and needs no key.

TMDB ids come from MovieLens ``links.csv``; titles without one are resolved
with TMDB's search endpoint (title + year). Results are cached in memory.
Only official trailers are linked: the service never hosts or streams films.
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.parse
import urllib.request
from collections import OrderedDict
from dataclasses import asdict, dataclass

from recsys.data.loader import display_title
from recsys.store.catalog import Catalog

log = logging.getLogger(__name__)

TMDB_API = "https://api.themoviedb.org/3"
TMDB_IMG = "https://image.tmdb.org/t/p/w342"


@dataclass
class TrailerInfo:
    movie_id: int
    youtube_id: str | None
    youtube_search_url: str
    imdb_url: str | None
    tmdb_url: str | None
    poster_url: str | None
    source: str  # "tmdb" | "wikidata" | "search"

    def as_dict(self) -> dict:
        return asdict(self)


class TrailerService:
    def __init__(
        self,
        catalog: Catalog,
        links: dict[int, tuple[int | None, int | None]],
        tmdb_api_key: str = "",
        timeout: float = 3.0,
        cache_size: int = 5000,
        prefetched: dict[int, tuple[str, str]] | None = None,
        wikidata: dict[int, str] | None = None,
    ):
        self.catalog = catalog
        self.links = links
        self.key = tmdb_api_key.strip()
        self.timeout = timeout
        self._cache: OrderedDict[int, TrailerInfo] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()
        # {movieId: (youtube_key, poster_path)} from data/tmdb.csv, built at deploy
        self.prefetched = prefetched or {}
        # {movieId: youtube_id} from data/wikidata_trailers.csv, built at deploy
        self.wikidata = wikidata or {}

    @property
    def tmdb_enabled(self) -> bool:
        return bool(self.key) or bool(self.prefetched)

    @property
    def mode(self) -> str:
        """What /v1/health reports: how trailers are found."""
        if self.tmdb_enabled:
            return "tmdb"
        if self.wikidata:
            return "wikidata"
        return "youtube_search"

    # ------------------------------------------------------------------ http
    def _tmdb(self, path: str, **params: str) -> dict | None:
        headers = {"Accept": "application/json"}
        if self.key.startswith("eyJ"):  # v4 read-access token
            headers["Authorization"] = f"Bearer {self.key}"
        else:
            params["api_key"] = self.key
        url = f"{TMDB_API}{path}?{urllib.parse.urlencode(params)}"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 (fixed https host)
                return json.loads(resp.read())
        except Exception as exc:  # network errors must never break the page
            log.warning("TMDB request failed for %s: %s", path, type(exc).__name__)
            return None

    @staticmethod
    def _pick_trailer(videos: list[dict]) -> str | None:
        yt = [v for v in videos if v.get("site") == "YouTube" and v.get("key")]
        if not yt:
            return None

        def rank(v: dict) -> tuple[int, int, int]:
            return (
                0 if v.get("type") == "Trailer" else 1 if v.get("type") == "Teaser" else 2,
                0 if v.get("official") else 1,
                0 if v.get("iso_639_1") in (None, "en") else 1,
            )

        return sorted(yt, key=rank)[0]["key"]

    # ------------------------------------------------------------------ api
    def search_url(self, movie_id: int) -> str:
        m = self.catalog.meta(movie_id)
        q = f"{display_title(m.title)} {m.year or ''} official trailer".replace("  ", " ")
        return "https://www.youtube.com/results?" + urllib.parse.urlencode({"search_query": q})

    def get(self, movie_id: int) -> TrailerInfo:
        with self._lock:
            if movie_id in self._cache:
                self._cache.move_to_end(movie_id)
                return self._cache[movie_id]
        info = self._lookup(movie_id)
        with self._lock:
            self._cache[movie_id] = info
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return info

    def _lookup(self, movie_id: int) -> TrailerInfo:
        imdb_id, tmdb_id = self.links.get(movie_id, (None, None))
        imdb_url = f"https://www.imdb.com/title/tt{imdb_id:07d}/" if imdb_id else None
        youtube_id = poster = None
        pre = self.prefetched.get(movie_id)
        if pre is not None:  # fetched at build time: no request needed now
            youtube_id = pre[0] or None
            poster = TMDB_IMG + pre[1] if pre[1] else None
        elif self.key:
            if tmdb_id is None:
                m = self.catalog.meta(movie_id)
                params = {"query": display_title(m.title)}
                if m.year:
                    params["year"] = str(m.year)
                found = self._tmdb("/search/movie", **params)
                if found and found.get("results"):
                    tmdb_id = int(found["results"][0]["id"])
            if tmdb_id is not None:
                details = self._tmdb(f"/movie/{tmdb_id}", append_to_response="videos")
                if details:
                    youtube_id = self._pick_trailer((details.get("videos") or {}).get("results", []))
                    if details.get("poster_path"):
                        poster = TMDB_IMG + details["poster_path"]
        source = "tmdb" if youtube_id else "search"
        if youtube_id is None and movie_id in self.wikidata:
            youtube_id, source = self.wikidata[movie_id], "wikidata"
        return TrailerInfo(
            movie_id=movie_id,
            youtube_id=youtube_id,
            youtube_search_url=self.search_url(movie_id),
            imdb_url=imdb_url,
            tmdb_url=f"https://www.themoviedb.org/movie/{tmdb_id}" if tmdb_id else None,
            poster_url=poster,
            source=source,
        )
