"""Deterministic synthetic interaction log on top of the real MovieLens catalog.

The real ``ratings.csv`` (25M rows) is not shipped with the repo. This generator
lets the service, tests, docker demo and CI evaluation run out of the box. It
is *not* a substitute for real data: absolute metric values on it are only
useful for comparing strategies against each other and catching regressions.

Structure baked in so that the strategies are distinguishable:
  * Zipf item popularity  -> a popularity baseline is non-trivial
  * latent taste clusters with cluster-specific "cult" items -> co-occurrence
    carries signal that genre metadata alone does not
  * franchise binge behaviour (watch the next sequel) -> diversity matters
  * timestamps -> time-based holdout and trending are meaningful
"""

from __future__ import annotations

import numpy as np
import pandas as pd

START_TS = 1_640_995_200  # 2022-01-01T00:00:00Z
SPAN_DAYS = 730


def generate_interactions(
    movies: pd.DataFrame,
    n_users: int = 2000,
    seed: int = 42,
    pool_size: int = 3000,
    n_clusters: int = 12,
    mean_interactions: float = 40.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    m = movies[movies["genres"].map(len) > 0].copy()
    m = m[m["year"].notna() & (m["year"] >= 1970)]

    # item pool: random sample + every member of any franchise that has >=2 titles in the catalog
    franchise_sizes = m.groupby("franchise")["movieId"].transform("size")
    # Low MovieLens ids are the long-established, widely rated titles; bias the
    # pool towards them so demos show recognisable films.
    id_rank = m["movieId"].rank(method="first").to_numpy()
    sampled = m.sample(n=min(pool_size, len(m)), weights=1.0 / (1.0 + id_rank / 1500.0), random_state=seed)
    fr_keys = set(sampled.loc[franchise_sizes.loc[sampled.index] >= 2, "franchise"])
    fr_keys.discard("")
    pool = pd.concat([sampled, m[m["franchise"].isin(fr_keys)]]).drop_duplicates("movieId")
    pool = pool[~pool["franchise"].isin({k for k in fr_keys if (m["franchise"] == k).sum() > 8})]
    pool = pool.reset_index(drop=True)
    n_items = len(pool)

    genres = sorted({g for gs in pool["genres"] for g in gs})
    gidx = {g: j for j, g in enumerate(genres)}
    gm = np.zeros((n_items, len(genres)), dtype=np.float64)
    for i, gs in enumerate(pool["genres"]):
        for g in gs:
            gm[i, gidx[g]] = 1.0 / len(gs)

    # popularity rank correlates with catalog age (low ids), plus noise
    noisy = np.log1p(pool["movieId"].to_numpy(dtype=np.float64)) + rng.normal(0, 1.0, n_items)
    pop_rank = np.argsort(np.argsort(noisy)) + 1
    popularity = 1.0 / pop_rank**0.9
    quality = rng.normal(0.0, 0.5, n_items)

    cluster_genres = rng.dirichlet(np.full(len(genres), 0.3), size=n_clusters)
    cluster_items = np.zeros((n_clusters, n_items))
    for c in range(n_clusters):
        fav = rng.choice(n_items, size=min(150, n_items), replace=False)
        cluster_items[c, fav] = rng.uniform(1.0, 3.0, len(fav))

    # franchise order (by release year) for binge behaviour
    pool["_row"] = np.arange(n_items)
    next_in_franchise: dict[int, int] = {}
    for _key, grp in pool[pool["franchise"].isin(fr_keys)].groupby("franchise"):
        rows = grp.sort_values("year")["_row"].tolist()
        for a, b in zip(rows, rows[1:]):
            next_in_franchise[a] = b

    movie_ids = pool["movieId"].to_numpy()
    records: list[tuple[str, int, float, int]] = []
    for u in range(1, n_users + 1):
        k = rng.choice(n_clusters, size=rng.integers(1, 3), replace=False)
        mix = rng.dirichlet(np.ones(len(k)))
        taste = (cluster_genres[k] * mix[:, None]).sum(axis=0)
        affinity = gm @ taste  # [0, 1]
        aff_c = (affinity - affinity.mean()) / (affinity.std() + 1e-9)
        boost = (cluster_items[k] * mix[:, None]).sum(axis=0)
        weights = popularity**0.7 * np.exp(1.2 * aff_c) * (1.0 + 4.0 * boost)
        n = int(np.clip(rng.lognormal(np.log(mean_interactions), 0.6), 8, 200))
        t = START_TS + rng.uniform(0, SPAN_DAYS * 0.6) * 86400
        seen = np.zeros(n_items, dtype=bool)
        last: int | None = None
        for _ in range(n):
            nxt = next_in_franchise.get(last) if last is not None else None
            if nxt is not None and not seen[nxt] and rng.random() < 0.6:
                item = nxt
            else:
                w = np.where(seen, 0.0, weights)
                s = w.sum()
                if s <= 0:
                    break
                item = int(rng.choice(n_items, p=w / s))
            seen[item] = True
            last = item
            r = 2.6 + 0.7 * aff_c[item] + quality[item] + 0.5 * min(boost[item], 1.0)
            r += rng.normal(0, 0.6)
            rating = float(np.clip(np.round(r * 2) / 2, 0.5, 5.0))
            t += rng.exponential(2.0) * 86400
            records.append((str(u), int(movie_ids[item]), rating, int(t)))

    df = pd.DataFrame(records, columns=["user_id", "movie_id", "rating", "timestamp"])
    df["rating"] = df["rating"].astype("float32")
    return df


def to_movielens_csv(df: pd.DataFrame, path) -> None:
    out = df.rename(columns={"user_id": "userId", "movie_id": "movieId"})
    out.to_csv(path, index=False)
