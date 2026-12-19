"""Browsing helpers for the demo page: "More like this" and mood filters.

* ``similar`` scores titles against one movie: co-occurrence (people who rated
  this also rated...) blended with content similarity (genres, era, tags, plot),
  at most two titles per franchise/series.
* Moods are fixed genre recipes ("feel-good" = comedy/animation/romance/...,
  never horror or war). A mood filters an ordinary recommendation list, so the
  ranking and diversity rules still apply.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recsys.store.catalog import Catalog
from recsys.store.interactions import InteractionIndex

CO_WEIGHT = 0.65
CONTENT_WEIGHT = 0.35
CONTENT_POOL = 200
MAX_PER_SERIES = 2


@dataclass(frozen=True)
class Mood:
    key: str
    label: str
    blurb: str
    any_of: tuple[str, ...]
    none_of: tuple[str, ...] = ()


MOODS: dict[str, Mood] = {
    m.key: m
    for m in (
        Mood(
            "feel_good",
            "Feel-good",
            "Light, warm and funny",
            ("Comedy", "Animation", "Children", "Musical", "Romance"),
            ("Horror", "War", "Thriller", "Crime", "Film-Noir"),
        ),
        Mood(
            "mind_bending",
            "Mind-bending",
            "Twisty sci-fi and mysteries",
            ("Sci-Fi", "Mystery"),
            ("Children", "Animation", "Musical"),
        ),
        Mood(
            "edge_of_seat",
            "Edge of your seat",
            "Action and thrillers",
            ("Action", "Thriller"),
            ("Children", "Musical"),
        ),
        Mood(
            "dark",
            "Dark & gritty",
            "Crime, noir and horror",
            ("Crime", "Film-Noir", "Horror", "War"),
            ("Children", "Animation", "Musical", "Comedy"),
        ),
        Mood(
            "heartfelt",
            "Heartfelt",
            "Drama and romance",
            ("Drama", "Romance"),
            ("Horror", "Action", "Sci-Fi"),
        ),
        Mood(
            "family",
            "Family night",
            "Animation and kids' films",
            ("Children", "Animation"),
            ("Horror", "Crime", "Film-Noir", "War"),
        ),
    )
}


def mood_mask(catalog: Catalog, mood: Mood) -> np.ndarray:
    """Boolean over catalog rows: has any ``any_of`` genre and no ``none_of`` genre."""
    cols = catalog.genre_list
    gm = catalog.genre_matrix
    want = [cols.index(g) for g in mood.any_of if g in cols]
    block = [cols.index(g) for g in mood.none_of if g in cols]
    ok = (gm[:, want] > 0).any(axis=1) if want else np.ones(len(catalog), dtype=bool)
    if block:
        ok &= ~(gm[:, block] > 0).any(axis=1)
    return np.asarray(ok).ravel()


def _series(catalog: Catalog, row: int) -> str:
    coll = int(catalog.collections[row]) if len(catalog.collections) > row else -1
    if coll >= 0:
        return f"c{coll}"
    key = str(catalog.franchises[row])
    return f"f{key}" if key else f"r{row}"


def similar(
    catalog: Catalog,
    index: InteractionIndex,
    movie_id: int,
    k: int = 12,
    exclude: set[int] | frozenset[int] = frozenset(),
) -> list[tuple[int, float, str]]:
    """Titles like ``movie_id``: [(movie_id, score in 0..1, reason)], best first.

    reason is "watched_together" when co-occurrence drives the score, else
    "similar_content"."""
    if movie_id not in catalog:
        return []
    index.ensure_size(len(catalog))
    r = catalog.index[movie_id]
    target = catalog.embeddings[r]

    co = index.neighbours[r]
    co_rows = co.indices.astype(np.int64)
    co_vals = co.data.astype(np.float32)
    if len(co_vals) and co_vals.max() > 0:
        co_vals = co_vals / co_vals.max()
    co_map = dict(zip(co_rows.tolist(), co_vals.tolist(), strict=True))

    pool = index.active_rows if len(index.active_rows) else np.arange(len(catalog))
    content_all = catalog.embeddings[pool] @ target
    n = min(CONTENT_POOL, len(pool))
    top = pool[np.argpartition(-content_all, n - 1)[:n]] if n else pool[:0]

    rows = np.unique(np.concatenate([co_rows, top]))
    rows = rows[rows != r]
    if exclude:
        hidden = np.fromiter((catalog.index[m] for m in exclude if m in catalog.index), dtype=np.int64)
        rows = rows[~np.isin(rows, hidden)]
    if not len(rows):
        return []
    content = np.clip(catalog.embeddings[rows] @ target, 0.0, 1.0)
    cov = np.array([co_map.get(int(x), 0.0) for x in rows], dtype=np.float32)
    score = CO_WEIGHT * cov + CONTENT_WEIGHT * content
    order = np.argsort(-score, kind="stable")

    out: list[tuple[int, float, str]] = []
    per_series: dict[str, int] = {}
    for i in order:
        row = int(rows[i])
        s = _series(catalog, row)
        if per_series.get(s, 0) >= MAX_PER_SERIES:
            continue
        per_series[s] = per_series.get(s, 0) + 1
        co_led = CO_WEIGHT * cov[i] >= CONTENT_WEIGHT * content[i]
        reason = "watched_together" if co_led else "similar_content"
        out.append((int(catalog.movie_ids[row]), round(float(score[i]), 4), reason))
        if len(out) >= k:
            break
    return out
