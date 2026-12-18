"""Download the MovieLens "latest-small" ratings (~100k ratings, 610 users)
and links at build time.

MovieLens data may not be redistributed, so it is fetched from GroupLens when
the service is built instead of being committed to the repo. A failed
download does not fail the build: the service then falls back to the
synthetic interaction log.

    python -m scripts.fetch_movielens [--force]
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recsys.config import Settings  # noqa: E402

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
MEMBERS = {"ratings.csv": "ratings_path", "links.csv": "links_path"}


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
    return written


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    s = Settings.from_env()
    if s.ratings_path.exists() and s.links_path.exists() and not args.force:
        logging.info("%s and %s already present; skipping download", s.ratings_path, s.links_path)
        return 0
    try:
        logging.info("downloading %s", args.url)
        with urllib.request.urlopen(args.url, timeout=60) as resp:  # noqa: S310 (fixed https host)
            data = resp.read()
        for p in extract(data, s):
            logging.info("wrote %s", p)
    except Exception as exc:
        logging.warning("MovieLens download failed (%s); the service will use synthetic data", exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
