"""Offline-built interaction index: item co-occurrence, popularity, rating
statistics, time-decayed trending, and per-user base profiles.

All item arrays are indexed by *catalog row*, not movie id.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd
from scipy import sparse

from recsys.domain import UserProfile
from recsys.store.als import FoldIn, train_als
from recsys.store.catalog import Catalog

SECONDS_PER_DAY = 86400.0
log = logging.getLogger(__name__)


class InteractionIndex:
    def __init__(
        self,
        catalog: Catalog,
        interactions: pd.DataFrame,
        *,
        positive_threshold: float = 4.0,
        neighbours_per_item: int = 100,
        trending_half_life_days: float = 30.0,
        rating_prior_strength: float = 20.0,
        rating_uncertainty: float = 1.0,
        history_seed_items: int = 30,
        reference_time: float | None = None,
        als_factors: int = 48,
        als_iterations: int = 10,
        als_reg: float = 0.1,
        als_alpha: float = 20.0,
        als_max_interactions: int = 3_000_000,
    ):
        self.catalog = catalog
        self.positive_threshold = positive_threshold
        self.history_seed_items = history_seed_items
        n_items = len(catalog)
        df = interactions[interactions["movie_id"].isin(catalog.index.keys())].copy()
        df["row"] = df["movie_id"].map(catalog.index).astype(np.int64)
        self.reference_time = float(
            reference_time if reference_time is not None else (df["timestamp"].max() if len(df) else 0.0)
        )

        # --- item statistics ------------------------------------------------
        counts = np.bincount(df["row"], minlength=n_items).astype(np.float32)
        rating_sum = np.bincount(df["row"], weights=df["rating"].fillna(0), minlength=n_items)
        rated = np.bincount(df["row"], weights=df["rating"].notna().astype(float), minlength=n_items)
        self.global_mean = float(df["rating"].mean()) if df["rating"].notna().any() else 3.5
        m = rating_prior_strength
        # Bayesian mean (shrunk towards the global mean), minus an uncertainty term
        # that fades with evidence: u / sqrt(n + 1) stars. A title with no ratings
        # sits at global mean - u, below any well-rated title, so "unknown" never
        # beats "known good"; heavily rated titles are scored on their mean.
        self.rating_uncertainty = rating_uncertainty
        bayes = (rating_sum + m * self.global_mean) / (rated + m)
        lower = bayes - rating_uncertainty / np.sqrt(rated + 1.0)
        self.popularity = counts
        self.rating_count = rated.astype(np.float32)
        self.rating_confidence = ((lower - 0.5) / 4.5).clip(0, 1).astype(np.float32)
        # rows with at least one interaction: the personalised content route only
        # searches these (cold items have their own slots in the generator)
        self.active_rows = np.flatnonzero(counts > 0)

        # --- time-decayed trending -----------------------------------------
        lam = math.log(2) / (trending_half_life_days * SECONDS_PER_DAY)
        age = np.maximum(self.reference_time - df["timestamp"].to_numpy(dtype=np.float64), 0.0)
        self.trending = np.bincount(df["row"], weights=np.exp(-lam * age), minlength=n_items).astype(
            np.float32
        )

        # --- co-occurrence neighbours (cosine, top-K per item) --------------
        pos = df[(df["rating"].isna()) | (df["rating"] >= positive_threshold)]
        users = pd.Categorical(pos["user_id"])
        x = sparse.csr_matrix(
            (np.ones(len(pos), dtype=np.float32), (users.codes, pos["row"].to_numpy())),
            shape=(len(users.categories), n_items),
        )
        x.data[:] = 1.0  # de-duplicate repeated (user, item) pairs
        x.sum_duplicates()
        x.data[:] = 1.0
        self.neighbours = self._topk_cosine(x, neighbours_per_item)

        # --- ALS item factors (second collaborative retriever) --------------
        self.item_factors: np.ndarray | None = None
        self.fold_in: FoldIn | None = None
        if als_factors > 0 and 0 < x.nnz <= als_max_interactions:
            self.item_factors = train_als(
                x, factors=als_factors, reg=als_reg, alpha=als_alpha, iterations=als_iterations
            )
            self.fold_in = FoldIn(self.item_factors, reg=als_reg, alpha=als_alpha)
        elif als_factors > 0 and x.nnz > als_max_interactions:
            log.warning("ALS skipped: %d interactions > als_max_interactions", x.nnz)

        # --- base user profiles ---------------------------------------------
        self.base_profiles: dict[str, UserProfile] = {}
        df = df.sort_values(["user_id", "timestamp"], kind="stable")
        gm = catalog.genre_matrix
        for uid, grp in df.groupby("user_id", sort=False):
            rows = grp["row"].to_numpy()
            ratings = grp["rating"].to_numpy(dtype=np.float64)
            positive_mask = np.isnan(ratings) | (ratings >= positive_threshold)
            pos_rows = rows[positive_mask]
            # Genre affinity: centred ratings so dislikes push affinity down.
            centred = np.where(np.isnan(ratings), 1.0, ratings - self.global_mean)
            aff_vec = (gm[rows] * centred[:, None]).sum(axis=0)
            aff = {catalog.genre_list[j]: float(v) for j, v in enumerate(aff_vec) if v != 0}
            self.base_profiles[str(uid)] = UserProfile(
                user_id=str(uid),
                seen={int(catalog.movie_ids[r]) for r in rows},
                recent_positive=[int(catalog.movie_ids[r]) for r in pos_rows[-history_seed_items:]],
                genre_affinity=aff,
            )

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _topk_cosine(x: sparse.csr_matrix, k: int, chunk: int = 2048) -> sparse.csr_matrix:
        n_items = x.shape[1]
        xc = x.tocsc()
        item_norm = np.sqrt(np.asarray(xc.sum(axis=0)).ravel()).astype(np.float32)
        active = np.flatnonzero(item_norm > 0)
        rows_out: list[np.ndarray] = []
        cols_out: list[np.ndarray] = []
        vals_out: list[np.ndarray] = []
        xt = xc.T.tocsr()
        for start in range(0, len(active), chunk):
            block = active[start : start + chunk]
            co = (xt[block] @ x).tocsr()  # |block| x n_items
            for bi, item in enumerate(block):
                s, e = co.indptr[bi], co.indptr[bi + 1]
                cols = co.indices[s:e]
                vals = co.data[s:e].astype(np.float32)
                keep = cols != item
                cols, vals = cols[keep], vals[keep]
                if len(cols) == 0:
                    continue
                vals = vals / (item_norm[item] * item_norm[cols])
                if len(cols) > k:
                    top = np.argpartition(-vals, k - 1)[:k]
                    cols, vals = cols[top], vals[top]
                rows_out.append(np.full(len(cols), item, dtype=np.int64))
                cols_out.append(cols.astype(np.int64))
                vals_out.append(vals)
        if not rows_out:
            return sparse.csr_matrix((n_items, n_items), dtype=np.float32)
        return sparse.csr_matrix(
            (np.concatenate(vals_out), (np.concatenate(rows_out), np.concatenate(cols_out))),
            shape=(n_items, n_items),
        )

    def ensure_size(self, n_items: int) -> None:
        """Pad item arrays after new movies are added to the catalog."""
        cur = len(self.popularity)
        if n_items <= cur:
            return
        pad = n_items - cur
        self.popularity = np.concatenate([self.popularity, np.zeros(pad, np.float32)])
        self.rating_count = np.concatenate([self.rating_count, np.zeros(pad, np.float32)])
        lower = self.global_mean - self.rating_uncertainty
        default_conf = np.float32(max(0.0, min(1.0, (lower - 0.5) / 4.5)))
        self.rating_confidence = np.concatenate(
            [self.rating_confidence, np.full(pad, default_conf, np.float32)]
        )
        self.trending = np.concatenate([self.trending, np.zeros(pad, np.float32)])
        if self.item_factors is not None and self.fold_in is not None:
            f = self.item_factors.shape[1]
            self.item_factors = np.vstack([self.item_factors, np.zeros((pad, f), np.float32)])
            self.fold_in.v = self.item_factors
            self.fold_in.unit = np.vstack([self.fold_in.unit, np.zeros((pad, f), np.float32)])
        self.neighbours = sparse.csr_matrix(
            (
                self.neighbours.data,
                self.neighbours.indices,
                np.concatenate([self.neighbours.indptr, np.full(pad, self.neighbours.indptr[-1])]),
            ),
            shape=(n_items, n_items),
        )

    def base_profile(self, user_id: str) -> UserProfile:
        p = self.base_profiles.get(user_id)
        if p is None:
            return UserProfile(user_id=user_id)
        # return a copy so callers can merge freely
        return UserProfile(
            user_id=p.user_id,
            seen=set(p.seen),
            recent_positive=list(p.recent_positive),
            genre_affinity=dict(p.genre_affinity),
        )
