"""Build the offline model state (catalog + interaction index) from settings."""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from recsys.config import Settings
from recsys.data.loader import load_movies, load_ratings, load_tags, load_tmdb
from recsys.data.synthetic import generate_interactions
from recsys.services.recommender import Recommender
from recsys.store.catalog import Catalog
from recsys.store.interactions import InteractionIndex

log = logging.getLogger(__name__)


def load_interactions(settings: Settings, movies: pd.DataFrame) -> pd.DataFrame:
    if settings.ratings_path.exists():
        log.info("loading ratings from %s", settings.ratings_path)
        df = load_ratings(settings.ratings_path, settings.max_users, settings.synthetic_seed)
        df.attrs["source"] = f"MovieLens ratings ({df['user_id'].nunique():,} users, {len(df):,} ratings)"
        return df
    if not settings.synthetic_if_missing:
        raise FileNotFoundError(f"ratings file not found: {settings.ratings_path}")
    log.warning(
        "ratings file %s missing; generating synthetic interactions (%d users, seed=%d)",
        settings.ratings_path,
        settings.synthetic_users,
        settings.synthetic_seed,
    )
    df = generate_interactions(movies, settings.synthetic_users, settings.synthetic_seed)
    df.attrs["source"] = f"synthetic ({settings.synthetic_users:,} users, {len(df):,} interactions)"
    return df


def build_index(settings: Settings, catalog: Catalog, interactions: pd.DataFrame) -> InteractionIndex:
    return InteractionIndex(
        catalog,
        interactions,
        positive_threshold=settings.positive_rating_threshold,
        trending_half_life_days=settings.trending_half_life_days,
        rating_prior_strength=settings.rating_prior_strength,
        rating_uncertainty=settings.rating_uncertainty,
        history_seed_items=settings.history_seed_items,
        neighbours_per_item=settings.neighbours_per_item,
        als_factors=settings.als_factors,
        als_iterations=settings.als_iterations,
        als_reg=settings.als_reg,
        als_alpha=settings.als_alpha,
        als_max_interactions=settings.als_max_interactions,
    )


# Settings that change what the offline model contains. Anything else (ranker
# weights, timeouts, limits) is read fresh at start and never invalidates it.
MODEL_SETTINGS = (
    "positive_rating_threshold",
    "trending_half_life_days",
    "rating_prior_strength",
    "rating_uncertainty",
    "history_seed_items",
    "neighbours_per_item",
    "als_factors",
    "als_iterations",
    "als_reg",
    "als_alpha",
    "als_max_interactions",
    "content_text_weight",
    "content_text_dims",
    "max_users",
    "synthetic_if_missing",
    "synthetic_users",
    "synthetic_seed",
)
MODEL_FORMAT = 2


def _file_digest(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_fingerprint(settings: Settings) -> str:
    """Changes whenever the data, the model-shaping settings or the library
    versions change, so a stale artifact is never loaded."""
    parts = {
        "format": MODEL_FORMAT,
        "movies": _file_digest(settings.movies_path),
        "ratings": _file_digest(settings.ratings_path),
        "tags": _file_digest(settings.tags_path),
        "tmdb": _file_digest(settings.tmdb_path),
        "settings": {k: str(getattr(settings, k)) for k in MODEL_SETTINGS},
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _build(settings: Settings, interactions: pd.DataFrame | None) -> tuple[Catalog, InteractionIndex, str]:
    movies = load_movies(settings.movies_path)
    catalog = Catalog(movies)
    attach_metadata(settings, catalog)
    if interactions is None:
        interactions = load_interactions(settings, movies)
    index = build_index(settings, catalog, interactions)
    return catalog, index, interactions.attrs.get("source", "custom")


def attach_metadata(settings: Settings, catalog: Catalog) -> None:
    """User tags + TMDB overviews as text features; TMDB collections as series."""
    tags = load_tags(settings.tags_path)
    tmdb = load_tmdb(settings.tmdb_path)
    text = dict(tags)
    for row in tmdb.itertuples(index=False):
        if row.overview:
            text[int(row.movieId)] = f"{text.get(int(row.movieId), '')} {row.overview}".strip()
    collections = {
        int(r.movieId): int(r.collection_id)
        for r in tmdb.itertuples(index=False)
        if not pd.isna(r.collection_id)
    }
    if text or collections:
        catalog.attach_metadata(
            text=text,
            collections=collections,
            text_weight=settings.content_text_weight,
            text_dims=settings.content_text_dims,
        )
        log.info(
            "metadata: %d titles with text (%d embedded), %d in TMDB collections",
            len(text),
            catalog.text_coverage,
            len(collections),
        )


def save_model(settings: Settings, path: Path | None = None) -> Path:
    """Build the catalog + index and write them with their fingerprint."""
    path = path or settings.model_path
    catalog, index, source = _build(settings, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    payload = {
        "fingerprint": model_fingerprint(settings),
        "catalog": catalog,
        "index": index,
        "data_source": source,
    }
    with tmp.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return path


def _load_model(settings: Settings) -> tuple[Catalog, InteractionIndex, str] | None:
    path = settings.model_path
    if not path.exists():
        return None
    t0 = time.perf_counter()
    try:
        with path.open("rb") as f:
            # trusted input: written by save_model during this deployment's own build
            payload = pickle.load(f)  # noqa: S301
    except Exception:
        log.exception("could not read %s; rebuilding", path)
        return None
    if payload.get("fingerprint") != model_fingerprint(settings):
        log.warning("%s is stale (data, settings or library versions changed); rebuilding", path)
        return None
    log.info("loaded prebuilt model from %s in %.1fs", path, time.perf_counter() - t0)
    return payload["catalog"], payload["index"], payload["data_source"]


def build_recommender(settings: Settings, interactions: pd.DataFrame | None = None) -> Recommender:
    loaded = _load_model(settings) if interactions is None else None
    catalog, index, source = loaded or _build(settings, interactions)
    rec = Recommender(catalog, index, settings)
    rec.data_source = source
    return rec
