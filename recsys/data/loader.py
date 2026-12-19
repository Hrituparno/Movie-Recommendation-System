"""Loading of the MovieLens catalog and interaction log.

The title-cleaning and genre-splitting here are carried over from the original
notebook (``notebooks/Movie Recommendation System.ipynb``), minus its
Colab-specific paths.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

NO_GENRE = "(no genres listed)"

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")
_AKA_RE = re.compile(r"\((?:a\.k\.a\.|aka)[^)]*\)", re.IGNORECASE)
_SEQUEL_TAIL_RE = re.compile(
    r"(?:\s+(?:part|chapter|episode|vol\.?|volume))?\s+(?:\d+|[ivx]+)\s*$", re.IGNORECASE
)
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
_TRAILING_ARTICLE_RE = re.compile(r",\s*(?:the|a|an)\s*$", re.IGNORECASE)


def clean_title(title: str) -> str:
    """Original notebook behaviour: keep only alphanumerics and spaces."""
    return re.sub("[^a-zA-Z0-9 ]", "", title)


_ARTICLE_TAIL_RE = re.compile(r"^(.*?), (The|A|An|Les|La|Le|L'|Il|Das|Der|Die|El)(\s*\(.*\))?$")


def display_title(title: str, with_year: bool = False) -> str:
    """``Dark Knight, The (2008)`` -> ``The Dark Knight`` (MovieLens moves
    leading articles to the end of titles)."""
    year = extract_year(title)
    t = _YEAR_RE.sub("", title.strip()).strip()
    m = _ARTICLE_TAIL_RE.match(t)
    if m:
        art = m.group(2)
        t = f"{art}{'' if art.endswith(chr(39)) else ' '}{m.group(1)}{m.group(3) or ''}"
    return f"{t} ({year})" if with_year and year else t


def extract_year(title: str) -> int | None:
    m = _YEAR_RE.search(title.strip())
    return int(m.group(1)) if m else None


def franchise_key(title: str) -> str:
    """Heuristic series key so sequels collapse together.

    ``Toy Story 2 (1999)`` -> ``toy story``;
    ``Harry Potter and the Goblet of Fire (2005)`` -> ``harry potter``;
    ``Star Wars: Episode V - The Empire Strikes Back (1980)`` -> ``star wars``.
    """
    t = _YEAR_RE.sub("", title.strip())
    t = _AKA_RE.sub("", t).strip()
    t = _TRAILING_ARTICLE_RE.sub("", t)
    t = re.split(r":| - ", t, maxsplit=1)[0]
    t = re.sub(r"\(.*?\)", "", t)
    t = t.lower().strip()
    # "Indiana Jones and the Temple of Doom" -> "indiana jones"
    m = re.match(r"^(\w+(?:\s+\w+)+?)\s+and\s+the\s+\w+", t)
    if m and len(m.group(1).split()) >= 2:
        t = m.group(1)
    prev = None
    while prev != t:
        prev = t
        t = _SEQUEL_TAIL_RE.sub("", t).strip()
    t = _LEADING_ARTICLE_RE.sub("", t)
    t = re.sub(r"[^a-z0-9 ]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def load_movies(path: Path) -> pd.DataFrame:
    """Return the catalog with derived columns.

    Columns: movieId, title, genres (list[str]), genres_text, clean_title, year,
    franchise.
    """
    if not path.exists():
        raise FileNotFoundError(f"movies file not found: {path}")
    df = pd.read_csv(path, dtype={"movieId": "int64", "title": "string", "genres": "string"})
    df["title"] = df["title"].fillna("").astype(str)
    raw = df["genres"].fillna(NO_GENRE).astype(str)
    df["genres"] = raw.map(lambda g: [] if g == NO_GENRE else g.split("|"))
    df["genres_text"] = df["genres"].map(" ".join)  # notebook: genres_list
    df["clean_title"] = df["title"].map(clean_title)
    df["year"] = df["title"].map(extract_year)
    df["franchise"] = df["title"].map(franchise_key)
    return df.reset_index(drop=True)


def load_ratings(path: Path, max_users: int = 0, seed: int = 0) -> pd.DataFrame:
    """Load a MovieLens ``ratings.csv`` (userId,movieId,rating,timestamp).

    ``user_id`` is returned as a string so the API can accept non-numeric ids.
    """
    df = pd.read_csv(
        path,
        dtype={"userId": "int64", "movieId": "int64", "rating": "float32", "timestamp": "int64"},
    )
    if max_users and df["userId"].nunique() > max_users:
        rng = np.random.default_rng(seed)
        keep = rng.choice(df["userId"].unique(), size=max_users, replace=False)
        df = df[df["userId"].isin(keep)]
    df = df.rename(columns={"userId": "user_id", "movieId": "movie_id"})
    df["user_id"] = df["user_id"].astype(str)
    return df[["user_id", "movie_id", "rating", "timestamp"]].reset_index(drop=True)


def load_links(path: Path) -> dict[int, tuple[int | None, int | None]]:
    """MovieLens ``links.csv`` -> {movieId: (imdbId, tmdbId)}; empty if missing."""
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype={"movieId": "int64", "imdbId": "Int64", "tmdbId": "Int64"})
    return {
        int(r.movieId): (
            None if pd.isna(r.imdbId) else int(r.imdbId),
            None if pd.isna(r.tmdbId) else int(r.tmdbId),
        )
        for r in df.itertuples(index=False)
    }


def load_tags(path: Path) -> dict[int, str]:
    """MovieLens ``tags.csv`` -> {movieId: "space separated, lower-cased tags"}."""
    if not path.exists():
        return {}
    df = pd.read_csv(path, usecols=["movieId", "tag"], dtype={"movieId": "int64", "tag": "string"})
    df = df.dropna()
    df["tag"] = df["tag"].str.lower().str.strip()
    return {int(m): " ".join(g) for m, g in df.groupby("movieId")["tag"]}


def load_wikidata_trailers(path: Path) -> dict[int, str]:
    """``data/wikidata_trailers.csv`` -> {movieId: youtube id}; empty if missing."""
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype={"movieId": "int64", "youtube_key": "string"}, keep_default_na=False)
    return {int(m): str(k) for m, k in zip(df["movieId"], df["youtube_key"], strict=True) if k}


TMDB_COLUMNS = ["movieId", "collection_id", "overview", "poster_path", "youtube_key"]


def load_tmdb(path: Path) -> pd.DataFrame:
    """``data/tmdb.csv`` written by ``scripts.fetch_tmdb`` (empty frame if absent)."""
    if not path.exists():
        return pd.DataFrame(columns=TMDB_COLUMNS)
    df = pd.read_csv(path, dtype={"movieId": "int64", "collection_id": "Int64"}, keep_default_na=False)
    for col in ("overview", "poster_path", "youtube_key"):
        df[col] = df[col].fillna("").astype(str)
    return df[TMDB_COLUMNS]
