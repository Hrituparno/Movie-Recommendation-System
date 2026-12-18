"""Build the offline model state (catalog + interaction index) from settings."""

from __future__ import annotations

import logging

import pandas as pd

from recsys.config import Settings
from recsys.data.loader import load_movies, load_ratings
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
    )


def build_recommender(settings: Settings, interactions: pd.DataFrame | None = None) -> Recommender:
    movies = load_movies(settings.movies_path)
    catalog = Catalog(movies)
    if interactions is None:
        interactions = load_interactions(settings, movies)
    rec = Recommender(catalog, build_index(settings, catalog, interactions), settings)
    rec.data_source = interactions.attrs.get("source", "custom")
    return rec
