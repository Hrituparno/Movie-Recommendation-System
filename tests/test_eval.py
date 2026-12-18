import math

import pandas as pd
import pytest

from eval.metrics import catalog_coverage, consecutive_repeat_rate, ndcg_at_k, recall_at_k
from eval.run_eval import time_split


def test_recall_and_ndcg():
    rec = [1, 2, 3, 4]
    assert recall_at_k(rec, {2, 9}, 20) == 0.5
    assert ndcg_at_k(rec, {1}, 10) == 1.0
    assert ndcg_at_k(rec, {2}, 10) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k(rec, {9}, 10) == 0.0
    assert catalog_coverage([[1, 2], [2, 3]], 10) == 0.3
    assert consecutive_repeat_rate([["a", "a", "b"]]) == 0.5


def test_time_split_holds_out_most_recent():
    df = pd.DataFrame(
        {
            "user_id": ["u"] * 6 + ["short"] * 2,
            "movie_id": [10, 11, 12, 13, 14, 15, 1, 2],
            "rating": [4.0] * 8,
            "timestamp": [60, 10, 50, 20, 40, 30, 1, 2],  # shuffled on purpose
        }
    )
    train, test = time_split(df, holdout=2, min_train=3)
    assert set(test["movie_id"]) == {10, 12}  # the two latest timestamps
    assert train["timestamp"][train.user_id == "u"].max() < test["timestamp"].min()
    assert "short" not in set(test["user_id"])  # too few interactions to split
    assert set(train[train.user_id == "short"]["movie_id"]) == {1, 2}


def test_baseline_check(tmp_path):
    import json

    from eval.run_eval import check_baseline

    run = {"data": "d", "holdout": 5, "results": {"A": {"recall@20": 0.30, "ndcg@10": 0.20}}}
    base = tmp_path / "baseline.json"
    assert check_baseline(run, base, 0.05) == []  # no baseline yet -> nothing to fail
    base.write_text(json.dumps({**run, "results": {"A": {"recall@20": 0.31, "ndcg@10": 0.20}}}))
    assert check_baseline(run, base, 0.05) == []  # 3% drop is within 5%
    base.write_text(json.dumps({**run, "results": {"A": {"recall@20": 0.40, "ndcg@10": 0.20}}}))
    failures = check_baseline(run, base, 0.05)
    assert len(failures) == 1 and "recall@20" in failures[0]
    base.write_text(json.dumps({**run, "data": "other"}))
    assert check_baseline(run, base, 0.05) == []  # different data -> skipped
