"""Stage 2 — weighted scoring of the candidate pool.

final = w_sim * similarity
      + w_rec * recency           (exp decay on release age)
      + w_rc  * rating_confidence (Bayesian-shrunk mean rating, [0, 1])
      + w_ga  * genre_affinity    (cosine of user genre affinity vs item genres, [0, 1])
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np

from recsys.config import RankerWeights
from recsys.domain import Candidate, ScoredItem, UserProfile
from recsys.store.catalog import Catalog
from recsys.store.interactions import InteractionIndex


class Ranker:
    def __init__(
        self,
        catalog: Catalog,
        index: InteractionIndex,
        weights: RankerWeights,
        recency_half_life_years: float = 15.0,
    ):
        self.catalog = catalog
        self.index = index
        self.weights = weights
        self.half_life = recency_half_life_years
        ref = index.reference_time or datetime.now(UTC).timestamp()
        self.reference_year = datetime.fromtimestamp(ref, tz=UTC).year

    def user_genre_vector(self, profile: UserProfile) -> np.ndarray:
        aff = dict(profile.genre_affinity)
        for g in profile.onboarding_genres:
            aff[g] = aff.get(g, 0.0) + 1.0
        return self.catalog.genre_vector(aff)

    def score(self, profile: UserProfile, candidates: list[Candidate]) -> list[ScoredItem]:
        if not candidates:
            return []
        cat, w = self.catalog, self.weights
        self.index.ensure_size(len(cat))
        rows = np.array([cat.index[c.movie_id] for c in candidates], dtype=np.int64)
        sim = np.array([c.similarity for c in candidates], dtype=np.float32)

        years = cat.years[rows]
        age = np.where(np.isnan(years), 30.0, np.maximum(self.reference_year - years, 0.0))
        recency = np.exp(-math.log(2) * age / self.half_life).astype(np.float32)

        rating_conf = self.index.rating_confidence[rows]

        uvec = self.user_genre_vector(profile)
        un = float(np.linalg.norm(uvec))
        if un > 0:
            gm = cat.genre_matrix[rows]
            gn = np.linalg.norm(gm, axis=1)
            cos = np.divide(gm @ uvec, gn * un, out=np.zeros(len(rows), np.float32), where=gn > 0)
            genre_aff = (cos + 1.0) / 2.0
        else:
            genre_aff = np.full(len(rows), 0.5, np.float32)

        final = (
            w.similarity * sim
            + w.recency * recency
            + w.rating_confidence * rating_conf
            + w.genre_affinity * genre_aff
        )
        items = [
            ScoredItem(
                movie_id=c.movie_id,
                because=c.because,
                score=float(final[i]),
                breakdown={
                    "similarity": round(float(sim[i]), 4),
                    "recency": round(float(recency[i]), 4),
                    "rating_confidence": round(float(rating_conf[i]), 4),
                    "genre_affinity": round(float(genre_aff[i]), 4),
                },
            )
            for i, c in enumerate(candidates)
        ]
        items.sort(key=lambda s: s.score, reverse=True)
        return items
