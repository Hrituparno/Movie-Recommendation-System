"""Movie catalog with content vectors.

Content embedding (dense, L2-normalised rows) = weighted concat of
  * TF-IDF over genres  (carried over from the notebook's genre vectoriser)
  * release-decade one-hot
so a single mat-vec gives a blended genre+era cosine similarity. A separate
sparse TF-IDF over cleaned titles (also from the notebook) is used for
near-duplicate detection in the diversity stage and for cold-item similarity.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from recsys.data.loader import clean_title, extract_year, franchise_key, load_movies

GENRE_WEIGHT = 0.85
DECADE_WEIGHT = 0.15
DECADES = list(range(1870, 2040, 10))


@dataclass(frozen=True)
class MovieMeta:
    movie_id: int
    title: str
    genres: tuple[str, ...]
    year: int | None
    franchise: str


class Catalog:
    def __init__(self, movies: pd.DataFrame):
        self._lock = threading.RLock()
        self._df = movies.reset_index(drop=True)
        # ids added at runtime with no interaction history (cold items)
        self.new_movie_ids: set[int] = set()
        self._genre_vec = TfidfVectorizer(token_pattern=r"[^|]+", lowercase=True)
        genre_docs = self._df["genres"].map(lambda gs: "|".join(gs) if gs else "none")
        self._genre_vec.fit(genre_docs)
        self._title_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self._title_vec.fit(self._df["clean_title"].str.lower())
        self._rebuild()

    # ------------------------------------------------------------------ build
    @classmethod
    def from_csv(cls, path: Path) -> Catalog:
        return cls(load_movies(path))

    def _rebuild(self) -> None:
        df = self._df
        self.movie_ids = df["movieId"].to_numpy(dtype=np.int64)
        self.index: dict[int, int] = {int(m): i for i, m in enumerate(self.movie_ids)}
        self.genre_names: list[str] = [g for g in self._genre_vec.get_feature_names_out()]
        genre_docs = df["genres"].map(lambda gs: "|".join(gs) if gs else "none")
        g = normalize(self._genre_vec.transform(genre_docs)).toarray().astype(np.float32)
        dec = np.zeros((len(df), len(DECADES)), dtype=np.float32)
        years = df["year"].to_numpy()
        for i, y in enumerate(years):
            if y is not None and not pd.isna(y):
                d = min(max(int(y) // 10 * 10, DECADES[0]), DECADES[-1])
                dec[i, DECADES.index(d)] = 1.0
        emb = np.hstack([g * np.sqrt(GENRE_WEIGHT), dec * np.sqrt(DECADE_WEIGHT)])
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings: np.ndarray = (emb / norms).astype(np.float32)
        # binary genre matrix (rows = movies, cols = canonical genre names)
        self.genre_list: list[str] = sorted({x for gs in df["genres"] for x in gs})
        self._genre_col = {x.lower(): j for j, x in enumerate(self.genre_list)}
        gm = np.zeros((len(df), len(self.genre_list)), dtype=np.float32)
        for i, gs in enumerate(df["genres"]):
            for x in gs:
                gm[i, self._genre_col[x.lower()]] = 1.0
        self.genre_matrix = gm
        self.title_tfidf: sparse.csr_matrix = normalize(
            self._title_vec.transform(df["clean_title"].str.lower())
        ).tocsr()
        self.years = np.array(
            [np.nan if (y is None or pd.isna(y)) else float(y) for y in years], dtype=np.float32
        )
        self.franchises = df["franchise"].to_numpy(dtype=object)
        self.titles = df["title"].to_numpy(dtype=object)
        self.genres = [tuple(gs) for gs in df["genres"]]

    # ---------------------------------------------------------------- queries
    def __len__(self) -> int:
        return len(self.movie_ids)

    def __contains__(self, movie_id: int) -> bool:
        return int(movie_id) in self.index

    def meta(self, movie_id: int) -> MovieMeta:
        i = self.index[int(movie_id)]
        y = self.years[i]
        return MovieMeta(
            movie_id=int(movie_id),
            title=str(self.titles[i]),
            genres=self.genres[i],
            year=None if np.isnan(y) else int(y),
            franchise=str(self.franchises[i]),
        )

    def search(self, query: str, k: int = 10, popularity: np.ndarray | None = None) -> list[int]:
        """Title search (the notebook's ``search_by_title``): TF-IDF cosine over
        cleaned titles, lightly boosted by popularity so well-known films win ties."""
        q = clean_title(query).lower().strip()
        if not q:
            return []
        vec = self._title_vec.transform([q])
        if vec.nnz == 0:
            return []
        sim = (self.title_tfidf @ vec.T).toarray().ravel()
        if popularity is not None and len(popularity) and popularity.max() > 0:
            n = min(len(popularity), len(sim))
            boost = np.zeros_like(sim)
            boost[:n] = np.log1p(popularity[:n]) / np.log1p(popularity.max())
            sim = np.where(sim > 0, sim * (0.85 + 0.15 * boost), 0.0)
        k = min(k, int((sim > 0).sum()))
        if k == 0:
            return []
        top = np.argpartition(-sim, k - 1)[:k]
        top = top[np.argsort(-sim[top], kind="stable")]
        return [int(self.movie_ids[r]) for r in top]

    def canonical_genre(self, name: str) -> str | None:
        j = self._genre_col.get(name.strip().lower())
        return None if j is None else self.genre_list[j]

    def genre_mask(self, genre: str) -> np.ndarray:
        j = self._genre_col.get(genre.strip().lower())
        if j is None:
            return np.zeros(len(self), dtype=bool)
        return self.genre_matrix[:, j] > 0

    def genre_vector(self, weights: dict[str, float]) -> np.ndarray:
        v = np.zeros(len(self.genre_list), dtype=np.float32)
        for g, w in weights.items():
            j = self._genre_col.get(g.lower())
            if j is not None:
                v[j] += w
        return v

    def content_profile(self, rows: list[int], weights: list[float] | None = None) -> np.ndarray:
        if not rows:
            return np.zeros(self.embeddings.shape[1], dtype=np.float32)
        w = np.ones(len(rows), dtype=np.float32) if weights is None else np.asarray(weights, np.float32)
        v = (self.embeddings[rows] * w[:, None]).sum(axis=0)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    # --------------------------------------------------------------- mutation
    def add_movie(self, movie_id: int, title: str, genres: list[str]) -> None:
        """Add a brand-new title (zero interactions). It becomes retrievable via
        the content route immediately."""
        with self._lock:
            if int(movie_id) in self.index:
                raise ValueError(f"movie {movie_id} already exists")
            row = {
                "movieId": int(movie_id),
                "title": title,
                "genres": list(genres),
                "genres_text": " ".join(genres),
                "clean_title": clean_title(title),
                "year": extract_year(title),
                "franchise": franchise_key(title),
            }
            self._df = pd.concat([self._df, pd.DataFrame([row])], ignore_index=True)
            self._rebuild()
            self.new_movie_ids.add(int(movie_id))
