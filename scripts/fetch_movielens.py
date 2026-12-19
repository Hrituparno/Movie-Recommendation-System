"""Download the MovieLens "latest-small" ratings (~100k ratings, 610 users)
and links at build time.

MovieLens data may not be redistributed, so it is fetched from GroupLens when
the service is built instead of being committed to the repo. A failed
download does not fail the build: the service then falls back to the
synthetic interaction log.

    python -m scripts.fetch_movielens [--force] [--no-model]

After the download it fetches TMDB metadata when ``RECSYS_TMDB_API_KEY`` is set
(``scripts.fetch_tmdb``), keyless trailers from Wikidata (``scripts.fetch_wikidata``)
and prebuilds the model (``scripts.build_model``), so
the deploy's build command stays a single step.
"""

from __future__ import annotations

import argparse
import io
import logging
import ssl
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recsys.config import Settings  # noqa: E402
from scripts import build_model, fetch_tmdb, fetch_wikidata  # noqa: E402

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
MEMBERS = {"ratings.csv": "ratings_path", "links.csv": "links_path"}
OPTIONAL_MEMBERS = {"tags.csv": "tags_path"}


def extract(zip_bytes: bytes, settings: Settings) -> list[Path]:
    written = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = {Path(n).name: n for n in zf.namelist()}
        for member, attr in MEMBERS.items():
            if member not in names:
                raise RuntimeError(f"{member} not found in archive")
            out: Path = getattr(settings, attr)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            tmp.write_bytes(zf.read(names[member]))
            tmp.replace(out)
            written.append(out)
        for member, attr in OPTIONAL_MEMBERS.items():
            if member in names:
                out = getattr(settings, attr)
                out.write_bytes(zf.read(names[member]))
                written.append(out)
    return written


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-model", action="store_true", help="skip prebuilding the model")
    ap.add_argument("--strict", action="store_true", help="exit 1 if the download fails (CI)")
    ap.add_argument("--zip", type=Path, default=None, help="use an already downloaded archive")
    args = ap.parse_args(argv)
    s = Settings.from_env()
    if args.zip:
        for p in extract(args.zip.read_bytes(), s):
            logging.info("wrote %s", p)
    elif s.ratings_path.exists() and s.links_path.exists() and not args.force:
        logging.info("%s and %s already present; skipping download", s.ratings_path, s.links_path)
    elif not download(args.url, s) and args.strict:
        return 1
    if s.tmdb_api_key and not s.tmdb_path.exists():
        try:
            fetch_tmdb.run(s)
        except Exception:
            logging.exception("TMDB metadata fetch failed; continuing without it")
    if s.wikidata_trailers and not s.wikidata_path.exists():
        try:
            fetch_wikidata.run(s)
        except Exception:
            logging.exception("Wikidata trailer fetch failed; continuing without it")
    if not args.no_model:
        try:
            build_model.main([])
        except Exception:
            # the service can still build in memory at start; never fail the deploy here
            logging.exception("prebuilding the model failed; the service will build it at start")
    return 0


def _contexts() -> list[ssl.SSLContext]:
    """Default trust store first, then certifi's bundle: some Python builds (e.g.
    GitHub's setup-python) cannot verify files.grouplens.org with their own store.
    Verification is never disabled."""
    ctxs = [ssl.create_default_context()]
    try:
        import certifi

        ctxs.append(ssl.create_default_context(cafile=certifi.where()))
    except ImportError:
        pass
    return ctxs


def _get(url: str, attempts: int = 3) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "movie-recsys-build/2 (+github.com/Hrituparno)"})
    last: Exception | None = None
    for i in range(attempts):
        for ctx in _contexts():
            try:
                with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:  # noqa: S310
                    return resp.read()
            except Exception as exc:  # retried, then reported by the caller
                last = exc
        logging.warning("download attempt %d/%d failed: %r", i + 1, attempts, last)
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"could not download {url}: {last!r}")


def download(url: str, s: Settings) -> bool:
    try:
        logging.info("downloading %s", url)
        data = _get(url)
        for p in extract(data, s):
            logging.info("wrote %s", p)
        return True
    except Exception as exc:
        logging.warning("MovieLens download failed (%s); the service will use synthetic data", exc)
        return False


if __name__ == "__main__":
    raise SystemExit(main())
