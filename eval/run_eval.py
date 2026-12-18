"""Offline evaluation with a time-based holdout.

For every user, interactions are sorted by timestamp and the most recent
``--holdout`` interactions are held out; the rest is training data. The
relevant set is the held-out items rated >= the positive threshold. All model
state (co-occurrence, popularity, trending, ratings) is built from training
data only.

    python -m eval.run_eval                          # synthetic data, seed 42
    python -m eval.run_eval --ratings data/ratings.csv --max-users 5000

Prints a Markdown table; ``--json`` also writes the raw numbers.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.metrics import catalog_coverage, consecutive_repeat_rate, ndcg_at_k, recall_at_k  # noqa: E402
from recsys.bootstrap import build_index  # noqa: E402
from recsys.config import Settings  # noqa: E402
from recsys.data.loader import load_movies, load_ratings  # noqa: E402
from recsys.data.synthetic import generate_interactions  # noqa: E402
from recsys.services.recommender import Recommender  # noqa: E402
from recsys.store.catalog import Catalog  # noqa: E402


def time_split(df: pd.DataFrame, holdout: int, min_train: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(["user_id", "timestamp"], kind="stable")
    rank_from_end = df.groupby("user_id").cumcount(ascending=False)
    counts = df.groupby("user_id")["movie_id"].transform("size")
    eligible = counts >= holdout + min_train
    test = df[eligible & (rank_from_end < holdout)]
    train = df[~(eligible & (rank_from_end < holdout))]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ratings", type=Path, default=None, help="MovieLens ratings.csv (default: synthetic)")
    ap.add_argument("--movies", type=Path, default=None)
    ap.add_argument("--synthetic-users", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-users", type=int, default=0, help="subsample users from a real ratings file")
    ap.add_argument("--eval-users", type=int, default=0, help="evaluate on at most N users (0 = all)")
    ap.add_argument("--holdout", type=int, default=5, help="most-recent interactions held out per user")
    ap.add_argument("--min-train", type=int, default=5)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="fail (exit 1) if Recall@20 or NDCG@10 of any strategy drops below this saved result",
    )
    ap.add_argument("--tolerance", type=float, default=0.05, help="allowed relative drop vs baseline")
    args = ap.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    settings = Settings.from_env()
    if args.movies:
        settings = replace(settings, movies_path=args.movies)

    t0 = time.perf_counter()
    movies = load_movies(settings.movies_path)
    if args.ratings:
        data = load_ratings(args.ratings, args.max_users, args.seed)
        data_label = f"{args.ratings.name} ({data['user_id'].nunique()} users)"
    else:
        data = generate_interactions(movies, args.synthetic_users, args.seed)
        data_label = f"synthetic ({args.synthetic_users} users, seed={args.seed})"
    train, test = time_split(data, args.holdout, args.min_train)

    catalog = Catalog(movies)
    index = build_index(settings, catalog, train)
    rec = Recommender(catalog, index, settings)
    build_s = time.perf_counter() - t0

    relevant = (
        test[test["rating"] >= settings.positive_rating_threshold]
        .groupby("user_id")["movie_id"]
        .apply(lambda s: set(int(x) for x in s))
    )
    users = sorted(relevant.index, key=lambda u: (len(u), u))
    if args.eval_users and len(users) > args.eval_users:
        users = random.Random(args.seed).sample(users, args.eval_users)

    k_list, k_ndcg = 20, 10
    pop_order = np.argsort(-index.popularity, kind="stable")
    pop_ids = [int(catalog.movie_ids[r]) for r in pop_order[:5000] if index.popularity[r] > 0]

    def popularity(profile) -> list[int]:
        out = []
        for m in pop_ids:
            if m not in profile.seen:
                out.append(m)
                if len(out) == k_list:
                    break
        return out

    def als_only(profile) -> list[int]:
        fold = index.fold_in
        rows = [catalog.index[m] for m in profile.recent_positive[-settings.history_seed_items :]]
        if fold is None or not rows:
            return popularity(profile)
        w = 0.9 ** np.arange(len(rows) - 1, -1, -1)
        active = index.active_rows
        scores = fold.v[active] @ fold.user_vector(rows, w)
        order = active[np.argsort(-scores)]
        seen = {catalog.index[m] for m in profile.seen if m in catalog.index}
        return [int(catalog.movie_ids[r]) for r in order if r not in seen][:k_list]

    def candidates_only(profile) -> list[int]:
        if rec.is_cold_start(profile):
            return [i.movie_id for i in rec.cold_start(profile, k_list, None)]
        cands = rec.generate_candidates(profile, None)
        cands.sort(key=lambda c: c.similarity, reverse=True)
        return [c.movie_id for c in cands[:k_list]]

    def full_pipeline(profile) -> list[int]:
        return [i.movie_id for i in rec.recommend(profile, k_list).items]

    strategies = {
        "Popularity baseline": popularity,
        "ALS only": als_only,
        "Candidate generator only": candidates_only,
        "Two-stage + diversity re-rank": full_pipeline,
    }
    results: dict[str, dict[str, float]] = {}
    for name, fn in strategies.items():
        recalls, ndcgs, lists, keys = [], [], [], []
        t1 = time.perf_counter()
        for u in users:
            profile = index.base_profile(u)
            lst = fn(profile)
            rel = relevant[u]
            recalls.append(recall_at_k(lst, rel, k_list))
            ndcgs.append(ndcg_at_k(lst, rel, k_ndcg))
            lists.append(lst)
            keys.append([str(catalog.franchises[catalog.index[m]]) for m in lst])
        elapsed = time.perf_counter() - t1
        active_items = int((index.popularity > 0).sum())
        results[name] = {
            "recall@20": float(np.mean(recalls)),
            "ndcg@10": float(np.mean(ndcgs)),
            "coverage": catalog_coverage(lists, len(catalog)),
            "coverage_active": catalog_coverage(lists, active_items),
            "consecutive_same_franchise": consecutive_repeat_rate(keys),
            "ms_per_user": 1000 * elapsed / max(len(users), 1),
        }

    print(
        f"\n**Offline evaluation**: {data_label}; time-based holdout of the last "
        f"{args.holdout} interactions per user; {len(users)} users evaluated; "
        f"train={len(train):,} test={len(test):,} rows; model build {build_s:.1f}s\n"
    )
    print(
        "| Strategy | Recall@20 | NDCG@10 | Coverage (catalog) | Coverage (active items) "
        "| Consecutive same-franchise | ms/user |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, r in results.items():
        print(
            f"| {name} | {r['recall@20']:.4f} | {r['ndcg@10']:.4f} | {r['coverage']:.2%} "
            f"| {r['coverage_active']:.2%} | {r['consecutive_same_franchise']:.2%} | {r['ms_per_user']:.2f} |"
        )
    print()
    out = {"data": data_label, "users": len(users), "holdout": args.holdout, "results": results}
    if args.json:
        args.json.write_text(json.dumps(out, indent=2))
    if args.baseline:
        failures = check_baseline(out, args.baseline, args.tolerance)
        if failures:
            print("**Regression vs baseline:**\n\n" + "\n".join(f"- {f}" for f in failures))
            raise SystemExit(1)
    return out


def check_baseline(out: dict, path: Path, tolerance: float) -> list[str]:
    """Compare against a saved run on the same data. Returns failure messages."""
    if not path.exists():
        print(f"No baseline at {path} yet: save this run's --json output there to enable the check.\n")
        return []
    base = json.loads(path.read_text())
    if base.get("data") != out["data"] or base.get("holdout") != out["holdout"]:
        print(f"Baseline {path} is for different data ({base.get('data')}); skipping the check.\n")
        return []
    failures = []
    for strategy, metrics in base["results"].items():
        now = out["results"].get(strategy)
        if now is None:
            failures.append(f"{strategy}: missing from this run")
            continue
        for metric in ("recall@20", "ndcg@10"):
            floor = metrics[metric] * (1 - tolerance)
            if now[metric] < floor:
                failures.append(
                    f"{strategy} {metric}: {now[metric]:.4f} < {floor:.4f} "
                    f"(baseline {metrics[metric]:.4f}, tolerance {tolerance:.0%})"
                )
    print(f"Baseline check against {path}: {'FAILED' if failures else 'passed'}.\n")
    return failures


if __name__ == "__main__":
    main()
