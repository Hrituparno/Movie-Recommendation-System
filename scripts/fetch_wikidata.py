"""Fetch official trailer videos from Wikidata, with no API key.

Wikidata's "YouTube video ID" property (P1651) is attached to many films, but
most of those videos are the *full film* (often a 90-minute upload, sometimes
an unauthorised one). This script keeps only videos that are clearly trailers:

* the statement is qualified "object has role" = trailer (Q622550), or its
  title qualifier says "trailer" / "teaser"; and
* its duration, when recorded, is under 10 minutes; and
* its title does not say "full movie" / "full film".

Among a film's trailers it prefers the "trailer" role, English (or unspecified)
language, preferred rank and titles marked "official". Films are matched to
MovieLens through the IMDb ids in ``links.csv``. Writes
``data/wikidata_trailers.csv`` (movieId, youtube_key). Data from Wikidata is
CC0; the videos stay on YouTube and are embedded, never re-hosted.

    python -m scripts.fetch_wikidata
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recsys.config import Settings  # noqa: E402
from recsys.data.loader import load_links  # noqa: E402

log = logging.getLogger("fetch_wikidata")

ENDPOINT = "https://query.wikidata.org/sparql"
# Wikimedia asks automated clients to identify themselves
USER_AGENT = "MovieRecommendationSystem/1.0 (https://github.com/Hrituparno/Movie-Recommendation-System)"
TRAILER_ROLE = "http://www.wikidata.org/entity/Q622550"
ENGLISH = "http://www.wikidata.org/entity/Q1860"
PREFERRED = "http://wikiba.se/ontology#PreferredRank"
MAX_SECONDS = 600
YOUTUBE_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
TRAILER_WORDS = re.compile(r"trailer|teaser", re.I)
FULL_FILM_WORDS = re.compile(r"full\s*(movie|film|length)|complete\s+film", re.I)

QUERY = """
SELECT ?imdb ?yt ?role ?title ?dur ?lang ?rank WHERE {
  ?film wdt:P345 ?imdb; p:P1651 ?st.
  ?st ps:P1651 ?yt; wikibase:rank ?rank.
  FILTER(?rank != wikibase:DeprecatedRank)
  OPTIONAL { ?st pq:P3831 ?role }
  OPTIONAL { ?st pq:P1810|pq:P1476 ?title }
  OPTIONAL { ?st pq:P2047 ?dur }
  OPTIONAL { ?st pq:P407 ?lang }
  FILTER(STRSTARTS(?imdb, "tt"))
  FILTER(?role = wd:Q622550 || REGEX(STR(?title), "trailer|teaser", "i"))
}
"""


def query_wikidata(timeout: float = 120.0, retries: int = 3) -> list[dict]:
    body = urllib.parse.urlencode({"query": QUERY, "format": "json"}).encode()
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/sparql-results+json",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    for attempt in range(retries):
        try:
            req = urllib.request.Request(ENDPOINT, data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https host)
                return json.loads(resp.read())["results"]["bindings"]
        except urllib.error.HTTPError as e:
            log.warning("Wikidata HTTP %s (attempt %d)", e.code, attempt + 1)
            wait = float(e.headers.get("Retry-After", "5")) if e.code == 429 else 5.0
            time.sleep(min(wait, 60) * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
            log.warning("Wikidata request failed (attempt %d): %s", attempt + 1, type(e).__name__)
            time.sleep(5.0 * (attempt + 1))
    return []


def _val(row: dict, key: str) -> str:
    return (row.get(key) or {}).get("value", "")


def pick_trailers(rows: list[dict]) -> dict[str, str]:
    """SPARQL bindings -> {imdb tt-id: youtube id}, keeping only clear trailers."""
    # one statement can appear on several rows (several titles/roles/languages):
    # merge them per (film, video) first
    videos: dict[tuple[str, str], dict] = {}
    for r in rows:
        imdb, yt = _val(r, "imdb"), _val(r, "yt")
        if not imdb.startswith("tt") or not YOUTUBE_ID.match(yt):
            continue
        v = videos.setdefault(
            (imdb, yt), {"roles": set(), "titles": [], "durs": [], "langs": set(), "ranks": set()}
        )
        if _val(r, "role"):
            v["roles"].add(_val(r, "role"))
        if _val(r, "title"):
            v["titles"].append(_val(r, "title"))
        if _val(r, "lang"):
            v["langs"].add(_val(r, "lang"))
        v["ranks"].add(_val(r, "rank"))
        try:
            if _val(r, "dur"):
                v["durs"].append(float(_val(r, "dur")))
        except ValueError:
            pass

    best: dict[str, tuple[tuple, str]] = {}
    for (imdb, yt), v in videos.items():
        title = " ".join(v["titles"])
        role_trailer = TRAILER_ROLE in v["roles"]
        if not (role_trailer or TRAILER_WORDS.search(title)):
            continue
        if FULL_FILM_WORDS.search(title) or any(d >= MAX_SECONDS for d in v["durs"]):
            continue
        english = not v["langs"] or ENGLISH in v["langs"]
        key = (
            0 if role_trailer else 1,
            0 if english else 1,
            0 if PREFERRED in v["ranks"] else 1,
            0 if re.search(r"official", title, re.I) else 1,
            0 if v["durs"] else 1,  # a recorded short duration is extra evidence
            yt,  # deterministic tie-break
        )
        if imdb not in best or key < best[imdb][0]:
            best[imdb] = (key, yt)
    return {imdb: yt for imdb, (_k, yt) in best.items()}


def run(settings: Settings, fetch: Callable[[], list[dict]] = query_wikidata) -> int:
    if not settings.wikidata_trailers:
        log.info("RECSYS_WIKIDATA_TRAILERS is off; skipping Wikidata trailers")
        return 0
    links = load_links(settings.links_path)
    by_imdb = {f"tt{imdb:07d}": movie_id for movie_id, (imdb, _t) in links.items() if imdb is not None}
    if not by_imdb:
        log.info("no IMDb ids in %s; nothing to match", settings.links_path)
        return 0
    t0 = time.perf_counter()
    rows = fetch()
    if not rows:
        log.warning("Wikidata returned nothing; trailers fall back to YouTube search")
        return 0
    trailers = pick_trailers(rows)
    matched = sorted((by_imdb[i], yt) for i, yt in trailers.items() if i in by_imdb)
    out = settings.wikidata_path
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["movieId", "youtube_key"])
        w.writerows(matched)
    tmp.replace(out)
    log.info(
        "Wikidata: trailers for %d films; %d match MovieLens (%.1f%% of %d titles) in %.0fs",
        len(trailers),
        len(matched),
        100 * len(matched) / len(by_imdb),
        len(by_imdb),
        time.perf_counter() - t0,
    )
    return len(matched)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    run(Settings.from_env())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
