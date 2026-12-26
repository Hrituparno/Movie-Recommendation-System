"""Fetch TMDB metadata for every title in MovieLens ``links.csv``.

Writes ``data/tmdb.csv`` with: movieId, collection_id (film series), overview
(plot summary), poster_path and youtube_key (official trailer). The service
then shows posters and plays trailers without calling TMDB at request time,
uses overviews as content features, and treats collections as franchises.

Needs ``RECSYS_TMDB_API_KEY`` (a v3 key or a v4 read token). Without it the
script does nothing, so deploys work before a key is added.

    python -m scripts.fetch_tmdb [--workers 16] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recsys.config import Settings  # noqa: E402
from recsys.data.loader import TMDB_COLUMNS, load_links  # noqa: E402
from recsys.services.trailers import TMDB_API, TrailerService  # noqa: E402

log = logging.getLogger("fetch_tmdb")


def fetch_one(key: str, tmdb_id: int, timeout: float = 10.0, retries: int = 4) -> dict | None:
    params = {"append_to_response": "videos"}
    headers = {"Accept": "application/json"}
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    else:
        params["api_key"] = key
    url = f"{TMDB_API}/movie/{tmdb_id}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https host)
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code == 429:
                time.sleep(float(e.headers.get("Retry-After", "1")) + attempt)
                continue
            if e.code in (401, 403):
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(0.5 * (attempt + 1))
    return None


def to_row(movie_id: int, data: dict) -> dict:
    coll = data.get("belongs_to_collection") or {}
    videos = (data.get("videos") or {}).get("results", [])
    return {
        "movieId": movie_id,
        "collection_id": coll.get("id", ""),
        "overview": " ".join((data.get("overview") or "").split()),
        "poster_path": data.get("poster_path") or "",
        # several trailers, best first, separated by spaces: the page falls back
        # to the next one when YouTube has removed or blocked a video
        "youtube_key": " ".join(TrailerService._pick_trailers(videos)),
    }


def run(settings: Settings, workers: int = 16, limit: int = 0, fetch=fetch_one) -> int:  # noqa: ANN001
    key = settings.tmdb_api_key.strip()
    if not key:
        log.info("RECSYS_TMDB_API_KEY not set; skipping TMDB metadata")
        return 0
    links = load_links(settings.links_path)
    todo = [(m, t) for m, (_imdb, t) in sorted(links.items()) if t is not None]
    if limit:
        todo = todo[:limit]
    if not todo:
        log.info("no TMDB ids in %s; nothing to fetch", settings.links_path)
        return 0
    t0 = time.perf_counter()
    rows: list[dict] = []

    def job(item: tuple[int, int]) -> dict | None:
        movie_id, tmdb_id = item
        data = fetch(key, tmdb_id)
        return to_row(movie_id, data) if data else None

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(job, todo), 1):
                if row:
                    rows.append(row)
                if i % 1000 == 0:
                    log.info("TMDB: %d/%d", i, len(todo))
    except urllib.error.HTTPError as e:
        log.error("TMDB rejected the key (HTTP %s); skipping TMDB metadata", e.code)
        return 0
    out = settings.tmdb_path
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TMDB_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out)
    log.info("wrote %d TMDB rows to %s in %.0fs", len(rows), out, time.perf_counter() - t0)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only the first N titles (testing)")
    args = ap.parse_args(argv)
    run(Settings.from_env(), args.workers, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
