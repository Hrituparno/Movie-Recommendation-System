"""Build the catalog + interaction index once and save it for fast starts.

    python -m scripts.build_model [--out artifacts/model.pkl]

The service loads the file at start when its fingerprint (data files, model
settings, library versions) still matches; otherwise it rebuilds in memory.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recsys.bootstrap import save_model  # noqa: E402
from recsys.config import Settings  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    s = Settings.from_env()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=s.model_path)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    path = save_model(s, args.out)
    size_mb = path.stat().st_size / 1e6
    logging.info("wrote %s (%.1f MB) in %.1fs", path, size_mb, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
