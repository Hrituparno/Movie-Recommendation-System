"""Tune ranking settings on a validation split, then report on the test split.

Two nested time-based splits, so the reported numbers are never tuned on:

    |---------------- train_v ----------------|-- val (last 5) --|-- test (last 5) --|
    |------------------------ train (for the final model) ---------------------|

1. Search on (train_v -> val): stage-1 similarity mix, ranker weights, MMR
   lambda, and (when tags/TMDB text exist) the content text weight.
2. Rebuild on the full train split and compare default vs tuned on test.

    python -m eval.tune --ratings data/ratings.csv --json tuned.json

Prints Markdown (for the CI run summary) and the settings to adopt.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.metrics import ndcg_at_k, recall_at_k  # noqa: E402
from eval.run_eval import time_split  # noqa: E402
from recsys.bootstrap import attach_metadata, build_index  # noqa: E402
from recsys.config import RankerWeights, Settings  # noqa: E402
from recsys.data.loader import load_movies, load_ratings  # noqa: E402
from recsys.data.synthetic import generate_interactions  # noqa: E402
from recsys.services.recommender import Recommender  # noqa: E402
from recsys.store.catalog import Catalog  # noqa: E402

SIM_MIXES = [
    (0.5, 0.3, 0.2),
    (0.6, 0.2, 0.2),
    (0.4, 0.4, 0.2),
    (0.4, 0.3, 0.3),
    (0.7, 0.0, 0.3),
    (0.3, 0.5, 0.2),
]
MMR_LAMBDAS = [0.65, 0.75, 0.85, 0.95]


def build(settings: Settings, movies: pd.DataFrame, train: pd.DataFrame) -> Recommender:
    catalog = Catalog(movies)
    attach_metadata(settings, catalog)
    return Recommender(catalog, build_index(settings, catalog, train), settings)


def relevant_sets(test: pd.DataFrame, threshold: float) -> dict[str, set[int]]:
    pos = test[test["rating"] >= threshold]
    return {u: set(int(m) for m in g) for u, g in pos.groupby("user_id")["movie_id"]}


def apply(rec: Recommender, cfg: dict) -> None:
    w = RankerWeights(**cfg["weights"])
    rec.settings = replace(rec.settings, weights=w, mmr_lambda=cfg["mmr_lambda"])
    rec.ranker.weights = w
    rec.candidates.sim_mix = tuple(cfg["sim_mix"])


def score(rec: Recommender, relevant: dict[str, set[int]]) -> dict[str, float]:
    recalls, ndcgs = [], []
    for u, rel in relevant.items():
        items = [i.movie_id for i in rec.recommend(rec.index.base_profile(u), 20).items]
        recalls.append(recall_at_k(items, rel, 20))
        ndcgs.append(ndcg_at_k(items, rel, 10))
    r, n = float(np.mean(recalls)), float(np.mean(ndcgs))
    return {"recall@20": r, "ndcg@10": n, "objective": r + n}


def random_weights(rng: random.Random) -> dict[str, float]:
    raw = {
        "similarity": rng.uniform(0.4, 0.9),
        "recency": rng.choice([0.0, 0.03, 0.06, 0.1]),
        "rating_confidence": rng.uniform(0.0, 0.35),
        "genre_affinity": rng.uniform(0.0, 0.3),
    }
    total = sum(raw.values())
    return {k: round(v / total, 3) for k, v in raw.items()}


def search(rec: Recommender, relevant: dict[str, set[int]], start: dict, samples: int, seed: int) -> list:
    """Coordinate search: similarity mix -> ranker weights -> MMR lambda."""
    rng = random.Random(seed)
    tried: list[tuple[dict, dict]] = []

    def run(cfg: dict) -> dict:
        apply(rec, cfg)
        res = score(rec, relevant)
        tried.append((json.loads(json.dumps(cfg)), res))
        return res

    best_cfg, best = start, run(start)
    for mix in SIM_MIXES:
        cfg = {**best_cfg, "sim_mix": list(mix)}
        res = run(cfg)
        if res["objective"] > best["objective"]:
            best_cfg, best = cfg, res
    for _ in range(samples):
        cfg = {**best_cfg, "weights": random_weights(rng)}
        res = run(cfg)
        if res["objective"] > best["objective"]:
            best_cfg, best = cfg, res
    for lam in MMR_LAMBDAS:
        cfg = {**best_cfg, "mmr_lambda": lam}
        res = run(cfg)
        if res["objective"] > best["objective"]:
            best_cfg, best = cfg, res
    return sorted(tried, key=lambda t: -t[1]["objective"])


def fmt_cfg(cfg: dict) -> str:
    w = cfg["weights"]
    return (
        f"mix {'/'.join(f'{x:g}' for x in cfg['sim_mix'])} · "
        f"w {w['similarity']:.2f}/{w['recency']:.2f}/"
        f"{w['rating_confidence']:.2f}/{w['genre_affinity']:.2f} · "
        f"λ {cfg['mmr_lambda']:g}" + (f" · text {cfg['text_weight']:g}" if cfg.get("text_weight") else "")
    )


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ratings", type=Path, default=None)
    ap.add_argument("--synthetic-users", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout", type=int, default=5)
    ap.add_argument("--min-train", type=int, default=5)
    ap.add_argument("--samples", type=int, default=24, help="random ranker-weight samples")
    ap.add_argument("--text-weights", default="0,0.15,0.3", help="tried only if tags/TMDB text exist")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    base = Settings.from_env()
    movies = load_movies(base.movies_path)
    if args.ratings:
        data = load_ratings(args.ratings, base.max_users, args.seed)
        label = f"{args.ratings.name} ({data['user_id'].nunique()} users)"
    else:
        data = generate_interactions(movies, args.synthetic_users, args.seed)
        label = f"synthetic ({args.synthetic_users} users, seed={args.seed})"
    train, test = time_split(data, args.holdout, args.min_train)
    train_v, val = time_split(train, args.holdout, args.min_train)
    rel_val = relevant_sets(val, base.positive_rating_threshold)
    rel_test = relevant_sets(test, base.positive_rating_threshold)

    default = {
        "sim_mix": [base.sim_mix_cooccurrence, base.sim_mix_als, base.sim_mix_content],
        "weights": asdict(base.weights),
        "mmr_lambda": base.mmr_lambda,
        "text_weight": base.content_text_weight,
    }
    has_text = base.tags_path.exists() or base.tmdb_path.exists()
    text_weights = [float(x) for x in args.text_weights.split(",")] if has_text else [0.0]

    all_tried: list[tuple[dict, dict]] = []
    for tw in text_weights:
        s = replace(base, content_text_weight=tw)
        rec = build(s, movies, train_v)
        tried = search(rec, rel_val, {**default, "text_weight": tw}, args.samples, args.seed)
        for cfg, _res in tried:
            cfg["text_weight"] = tw
        all_tried += tried
    all_tried.sort(key=lambda t: -t[1]["objective"])
    seen: set[str] = set()
    unique = []
    for cfg, res in all_tried:  # the starting point is re-scored in each stage
        if fmt_cfg(cfg) not in seen:
            seen.add(fmt_cfg(cfg))
            unique.append((cfg, res))
    all_tried = unique
    best_cfg = all_tried[0][0]

    # final comparison on the untouched test split
    results = {}
    for name, cfg in (("Default settings", default), ("Tuned on validation", best_cfg)):
        rec = build(replace(base, content_text_weight=cfg.get("text_weight", 0.0)), movies, train)
        apply(rec, cfg)
        results[name] = score(rec, rel_test)

    print(
        f"\n**Ranking tuning**: {label}; validation = the 5 interactions before each user's last 5; "
        f"{len(all_tried)} configurations tried; text features "
        f"{'available' if has_text else 'not available'}; {time.perf_counter() - t0:.0f}s\n"
    )
    print("Top configurations on validation (mix = co-occurrence/ALS/content; w = similarity/recency/")
    print("rating confidence/genre affinity):\n")
    print("| # | Configuration | Recall@20 | NDCG@10 |")
    print("|---:|---|---:|---:|")
    for i, (cfg, res) in enumerate(all_tried[:5], 1):
        print(f"| {i} | {fmt_cfg(cfg)} | {res['recall@20']:.4f} | {res['ndcg@10']:.4f} |")
    print("\nOn the held-out test split:\n")
    print("| Settings | Recall@20 | NDCG@10 |")
    print("|---|---:|---:|")
    for name, res in results.items():
        print(f"| {name} | {res['recall@20']:.4f} | {res['ndcg@10']:.4f} |")
    w = best_cfg["weights"]
    print("\nSettings to adopt:\n\n```")
    print(f"RECSYS_SIM_MIX_COOCCURRENCE={best_cfg['sim_mix'][0]}")
    print(f"RECSYS_SIM_MIX_ALS={best_cfg['sim_mix'][1]}")
    print(f"RECSYS_SIM_MIX_CONTENT={best_cfg['sim_mix'][2]}")
    print(f"RECSYS_W_SIMILARITY={w['similarity']}")
    print(f"RECSYS_W_RECENCY={w['recency']}")
    print(f"RECSYS_W_RATING_CONFIDENCE={w['rating_confidence']}")
    print(f"RECSYS_W_GENRE_AFFINITY={w['genre_affinity']}")
    print(f"RECSYS_MMR_LAMBDA={best_cfg['mmr_lambda']}")
    print(f"RECSYS_CONTENT_TEXT_WEIGHT={best_cfg.get('text_weight', 0.0)}")
    print("```\n")
    out = {"data": label, "best": best_cfg, "test": results, "default": default}
    if args.json:
        args.json.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
