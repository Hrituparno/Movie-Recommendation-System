"""Seed sample interaction data.

Writes a deterministic synthetic MovieLens-format ``ratings.csv`` to
``RECSYS_RATINGS_PATH`` (default ``data/ratings.csv``) unless a file is already
there. Drop the real MovieLens ``ratings.csv`` at that path to use real data
instead.

    python -m scripts.seed [--users 2000] [--seed 42] [--force]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recsys.config import Settings  # noqa: E402
from recsys.data.loader import load_movies  # noqa: E402
from recsys.data.synthetic import generate_interactions, to_movielens_csv  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    s = Settings.from_env()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--users", type=int, default=s.synthetic_users)
    ap.add_argument("--seed", type=int, default=s.synthetic_seed)
    ap.add_argument("--out", type=Path, default=s.ratings_path)
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = ap.parse_args(argv)

    if args.out.exists() and not args.force:
        logging.info("%s already exists; leaving it alone (use --force to regenerate)", args.out)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_interactions(load_movies(s.movies_path), args.users, args.seed)
    tmp = args.out.with_suffix(".tmp")
    to_movielens_csv(df, tmp)
    tmp.replace(args.out)
    logging.info("wrote %s interactions for %s users to %s", f"{len(df):,}", args.users, args.out)


if __name__ == "__main__":
    main()
