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
    # Tuned on MovieLens latest-small with eval/tune.py (validation split, CI run
    # of 18 Dec 2026); on the held-out test split Recall@20 rose 0.185 -> 0.197.
    similarity: float = 0.786
    recency: float = 0.029
    rating_confidence: float = 0.125
    genre_affinity: float = 0.06


@dataclass(frozen=True)
class Settings:
    # --- data -------------------------------------------------------------
    movies_path: Path = REPO_ROOT / "data" / "movies.csv"
    # MovieLens-format ratings (userId,movieId,rating,timestamp). If the file is
    # missing and ``synthetic_if_missing`` is true, a deterministic synthetic
    # interaction log is generated on top of the real catalog.
    ratings_path: Path = REPO_ROOT / "data" / "ratings.csv"
    synthetic_if_missing: bool = True
    # Prebuilt catalog + interaction index (``python -m scripts.build_model``).
    # Loaded at start when its fingerprint matches the data and settings, which
    # turns a ~40 s rebuild on a small host into a few seconds of loading.
    model_path: Path = REPO_ROOT / "artifacts" / "model.pkl"
    # MovieLens links.csv (movieId,imdbId,tmdbId) used for trailer / poster lookup
    links_path: Path = REPO_ROOT / "data" / "links.csv"
    # MovieLens tags.csv (user tags) and TMDB metadata (scripts.fetch_tmdb) feed
    # optional text features; weight 0 keeps the content embedding genre + era
    tags_path: Path = REPO_ROOT / "data" / "tags.csv"
    tmdb_path: Path = REPO_ROOT / "data" / "tmdb.csv"
    content_text_weight: float = 0.15  # tuned; no effect without tags/TMDB text
    content_text_dims: int = 32
    # Optional TMDB credential (v3 API key or v4 read token) for embeddable
    # trailers and posters. Never commit it: set RECSYS_TMDB_API_KEY in the host.
    tmdb_api_key: str = ""
    # Keyless trailers from Wikidata (scripts.fetch_wikidata), used for titles
    # TMDB gives no trailer for; only videos marked as trailers are kept.
    wikidata_trailers: bool = True
    # Serve TMDB posters through /img on this app (image.tmdb.org is blocked on
    # some networks, notably Jio in India); false links to image.tmdb.org directly.
    proxy_posters: bool = True
    wikidata_path: Path = REPO_ROOT / "data" / "wikidata_trailers.csv"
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
    events_stream_maxlen: int = 10_000  # trimmed (approximately) past this; fits small Redis plans
    # Run the event consumer inside the API process. Defaults to on when no
    # Redis URL is set (in-process queue); docker-compose runs a separate worker.
    embedded_worker: bool = True
    # Public demo protections. demo_mode: profile writes only for server-issued
    # guest ids (POST /v1/guests) carrying their X-Guest-Token; dataset users are
    # read-only. guest_secret signs tokens (empty -> random per process).
    demo_mode: bool = False
    guest_secret: str = ""
    trust_proxy: bool = False  # take the client IP from X-Forwarded-For
    rate_limit_reads_per_min: int = 300  # 0 disables
    rate_limit_writes_per_min: int = 60
    rate_limit_guests_per_min: int = 10
    max_profiles: int = 5000  # in-memory profile store keeps the most recent N users
    max_items_per_user: int = 2000  # cap on a user's seen + skipped titles from events
    cache_ttl_seconds: int = 60
    idempotency_ttl_seconds: int = 24 * 3600

    # --- pipeline ---------------------------------------------------------
    candidate_pool_size: int = 100
    content_candidate_share: float = 0.2  # share of the pool reserved for the content route
    als_candidate_share: float = 0.3  # share reserved for the ALS route (0 when ALS is off)
    neighbours_per_item: int = 200  # co-occurrence neighbours kept per title
    # ALS retriever (0 factors disables it; skipped above als_max_interactions)
    als_factors: int = 48
    als_iterations: int = 10
    als_reg: float = 0.1
    als_alpha: float = 20.0
    als_max_interactions: int = 3_000_000
    # how stage 1's "similarity" blends its three signals
    sim_mix_cooccurrence: float = 0.4  # tuned, see RankerWeights
    sim_mix_als: float = 0.3
    sim_mix_content: float = 0.3
    history_seed_items: int = 30  # most-recent positive items used as CG seeds
    # Budget for the whole compute path (candidates + ranking + diversity, or the
    # cold-start blend). Past it the request is served from cached trending.
    # Free hosting tiers have a fraction of a CPU: raise it there (render.yaml).
    pipeline_timeout_ms: float = 50.0
    pipeline_workers: int = 4
    weights: RankerWeights = field(default_factory=RankerWeights)
    mmr_lambda: float = 0.75
    max_per_franchise: int = 2
    recency_half_life_years: float = 15.0
    trending_half_life_days: float = 30.0
    rating_prior_strength: float = 20.0
    rating_uncertainty: float = 1.0  # stars subtracted at 0 ratings, fading as 1/sqrt(n+1)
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
        # backwards-compatible name from v2.0
        if "pipeline_timeout_ms" not in kwargs and os.environ.get("RECSYS_RANKER_TIMEOUT_MS"):
            kwargs["pipeline_timeout_ms"] = float(os.environ["RECSYS_RANKER_TIMEOUT_MS"])
        return cls(**kwargs)  # type: ignore[arg-type]
