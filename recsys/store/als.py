"""Implicit-feedback ALS (Hu, Koren & Volinsky 2008) in plain numpy.

Learns item factors from positive interactions at build time. At request time a
user's vector is *folded in* from their recent positives with one small linear
solve, so the same model serves dataset users, brand-new guests after their
first rating, and anyone whose history changed a second ago.
"""

from __future__ import annotations

import logging
import time

import numpy as np
from scipy import sparse

log = logging.getLogger(__name__)


def _half_step(fixed: np.ndarray, x: sparse.csr_matrix, reg: float, alpha: float, out: np.ndarray) -> None:
    """Solve every row of ``out`` given the other side's factors ``fixed``."""
    f = fixed.shape[1]
    gram = fixed.T @ fixed + reg * np.eye(f, dtype=np.float64)
    for row in range(x.shape[0]):
        s, e = x.indptr[row], x.indptr[row + 1]
        if s == e:
            out[row] = 0.0
            continue
        idx = x.indices[s:e]
        conf = alpha * x.data[s:e]  # c - 1
        y = fixed[idx]
        a = gram + (y.T * conf) @ y
        b = (y * (1.0 + conf)[:, None]).sum(axis=0)
        out[row] = np.linalg.solve(a, b)


def train_als(
    x: sparse.csr_matrix,
    factors: int = 48,
    reg: float = 0.1,
    alpha: float = 20.0,
    iterations: int = 10,
    seed: int = 0,
) -> np.ndarray:
    """``x`` is users x items with positive weights. Returns item factors
    (items x factors, float32); rows of items with no interactions are zero."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_users, n_items = x.shape
    users = rng.normal(0, 0.01, (n_users, factors))
    items = rng.normal(0, 0.01, (n_items, factors))
    xt = x.T.tocsr()
    active_items = np.diff(xt.indptr) > 0
    items[~active_items] = 0.0
    for _ in range(iterations):
        _half_step(items, x, reg, alpha, users)
        _half_step(users, xt, reg, alpha, items)
    log.info(
        "ALS: %d users x %d items, %d factors, %d iterations in %.1fs",
        n_users,
        int(active_items.sum()),
        factors,
        iterations,
        time.perf_counter() - t0,
    )
    return items.astype(np.float32)


class FoldIn:
    """Computes a user vector from item ids + weights against fixed item factors."""

    def __init__(self, item_factors: np.ndarray, reg: float = 0.1, alpha: float = 20.0):
        self.v = item_factors
        self.alpha = alpha
        f = item_factors.shape[1]
        v64 = item_factors.astype(np.float64)
        self.gram = v64.T @ v64 + reg * np.eye(f)
        norms = np.linalg.norm(item_factors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.unit = (item_factors / norms).astype(np.float32)

    def user_vector(self, rows: list[int], weights: np.ndarray) -> np.ndarray:
        y = self.v[rows].astype(np.float64)
        conf = self.alpha * np.asarray(weights, dtype=np.float64)
        a = self.gram + (y.T * conf) @ y
        b = (y * (1.0 + conf)[:, None]).sum(axis=0)
        return np.linalg.solve(a, b).astype(np.float32)
