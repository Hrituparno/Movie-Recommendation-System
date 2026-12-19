"""Markdown report of how many MovieLens titles get an in-page trailer from
Wikidata, overall and among the most-rated titles (the ones visitors see).

    python -m eval.trailer_coverage
"""

from __future__ import annotations

import pandas as pd

from recsys.config import Settings
from recsys.data.loader import load_links, load_movies, load_wikidata_trailers


def report(settings: Settings, sample: int = 12) -> str:
    trailers = load_wikidata_trailers(settings.wikidata_path)
    movies = load_movies(settings.movies_path).set_index("movieId")["title"]
    links = load_links(settings.links_path)
    lines = ["| Titles | With a Wikidata trailer |", "|---|---:|"]
    share = len(trailers) / max(len(links), 1)
    lines.append(f"| All MovieLens titles ({len(links):,}) | {len(trailers):,} ({share:.1%}) |")
    if settings.ratings_path.exists():
        counts = pd.read_csv(settings.ratings_path, usecols=["movieId"])["movieId"].value_counts()
        for n in (50, 200, 1000):
            top = counts.index[:n]
            hit = sum(int(m) in trailers for m in top)
            lines.append(f"| {len(top)} most-rated | {hit} ({hit / max(len(top), 1):.0%}) |")
    lines += ["", "Sample (check these are trailers):", ""]
    for m, yt in list(sorted(trailers.items()))[:sample]:
        lines.append(f"- {movies.get(m, m)}: https://youtu.be/{yt}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(Settings.from_env()))
