"""Runtime configuration, read from environment variables (prefix ``RECSYS_``).

No secrets or machine-specific paths are hard-coded: every path is relative to
the repository root unless overridden through the environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(f"RECSYS_{name}", default)


@dataclass(frozen=True)
class RankerWeights:
    # Picked with a small grid on a *different* synthetic seed (7) than the one
    # reported in the README (42). Re-tune on real data.
    similarity: float = 0.60
    recency: float = 0.05
    rating_confidence: float = 0.20
    genre_affinity: float = 0.15


@dataclass(frozen=True)
class Settings:
    # --- data -------------------------------------------------------------
    movies_path: Path = REPO_ROOT / "data" / "movies.csv"
    # MovieLens-format ratings (userId,movieId,rating,timestamp). If the file is
    # missing and ``synthetic_if_missing`` is true, a deterministic synthetic
    # interaction log is generated on top of the real catalog.
    ratings_path: Path = REPO_ROOT / "data" / "ratings.csv"
    synthetic_if_missing: bool = True
    # MovieLens links.csv (movieId,imdbId,tmdbId) used for trailer / poster lookup
    links_path: Path = REPO_ROOT / "data" / "links.csv"
    # Optional TMDB credential (v3 API key or v4 read token) for embeddable
    # trailers and posters. Never commit it: set RECSYS_TMDB_API_KEY in the host.
    tmdb_api_key: str = ""
    synthetic_users: int = 2000
    synthetic_seed: int = 42
    # Cap on users loaded from a real ratings file (0 = all). Useful for the
    # 25M-row MovieLens dump on a laptop.
    max_users: int = 0

    # --- infrastructure ---------------------------------------------------
    # Empty string -> in-memory cache / profile store / in-process async queue.
    redis_url: str = ""
    events_stream: str = "recsys:events"
    events_group: str = "recsys-workers"
    # Run the event consumer inside the API process. Defaults to on when no
    # Redis URL is set (in-process queue); docker-compose runs a separate worker.
    embedded_worker: bool = True
    cache_ttl_seconds: int = 60
    idempotency_ttl_seconds: int = 24 * 3600

    # --- pipeline ---------------------------------------------------------
    candidate_pool_size: int = 100
    content_candidate_share: float = 0.3  # share of the pool reserved for content route
    history_seed_items: int = 30  # most-recent positive items used as CG seeds
    ranker_timeout_ms: float = 50.0
    weights: RankerWeights = field(default_factory=RankerWeights)
    mmr_lambda: float = 0.75
    max_per_franchise: int = 2
    recency_half_life_years: float = 15.0
    trending_half_life_days: float = 30.0
    rating_prior_strength: float = 20.0
    cold_start_genre_weight: float = 0.6
    positive_rating_threshold: float = 4.0

    @classmethod
    def from_env(cls) -> Settings:
        def b(v: str) -> bool:
            return v.strip().lower() in {"1", "true", "yes", "on"}

        defaults = cls()
        kwargs: dict[str, object] = {}
        for f in fields(cls):
            if f.name == "weights":
                continue
            raw = os.environ.get(f"RECSYS_{f.name.upper()}")
            if raw is None:
                continue
            current = getattr(defaults, f.name)
            if isinstance(current, bool):
                kwargs[f.name] = b(raw)
            elif isinstance(current, int):
                kwargs[f.name] = int(raw)
            elif isinstance(current, float):
                kwargs[f.name] = float(raw)
            elif isinstance(current, Path):
                p = Path(raw)
                kwargs[f.name] = p if p.is_absolute() else REPO_ROOT / p
            else:
                kwargs[f.name] = raw
        w = RankerWeights(
            similarity=float(_env("W_SIMILARITY", str(defaults.weights.similarity))),
            recency=float(_env("W_RECENCY", str(defaults.weights.recency))),
            rating_confidence=float(_env("W_RATING_CONFIDENCE", str(defaults.weights.rating_confidence))),
            genre_affinity=float(_env("W_GENRE_AFFINITY", str(defaults.weights.genre_affinity))),
        )
        kwargs["weights"] = w
        return cls(**kwargs)  # type: ignore[arg-type]
