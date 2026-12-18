"""Latency benchmark for GET /v1/recommendations: cache cold vs cache warm.

In-process (default) — drives the ASGI app through Starlette's TestClient, so
numbers exclude network but include routing, validation, pipeline, cache and
JSON serialisation:

    python -m eval.benchmark_latency --users 300
    python -m eval.benchmark_latency --redis-url redis://localhost:6379/0

Against a running server (e.g. docker compose):

    python -m eval.benchmark_latency --url http://localhost:8000 --users 300

The cold pass requests each user once (first request -> cache miss); the warm
pass repeats the same requests (cache hit). Prints a Markdown table.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recsys.config import Settings  # noqa: E402


def pct(xs: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(xs), p)) if xs else float("nan")


def run_passes(get, user_ids: list[str], limit: int, rounds: int) -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = {}
    for label in ("cold", "warm"):
        client_ms: list[float] = []
        server_ms: list[float] = []
        hits = 0
        sources: dict[str, int] = {}
        passes = 1 if label == "cold" else rounds
        for _ in range(passes):
            for u in user_ids:
                t = time.perf_counter()
                body = get(f"/v1/recommendations/{u}?limit={limit}")
                client_ms.append((time.perf_counter() - t) * 1000)
                server_ms.append(body["latency"]["total_ms"])
                hits += int(body["latency"]["cache_hit"])
                sources[body["source"]] = sources.get(body["source"], 0) + 1
        out[label] = {
            "client": client_ms,
            "server": server_ms,
            "hit_rate": [hits / len(client_ms)],
            "sources": [sources],
        }  # type: ignore[dict-item]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=None, help="benchmark a running server instead of in-process")
    ap.add_argument("--redis-url", default=None, help="in-process mode: use this Redis for cache/profiles")
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--cold-users", type=int, default=50, help="extra never-seen user ids (cold start)")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--warm-rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)
    run_tag = f"{int(time.time())}"

    if args.url:
        import httpx

        with httpx.Client(base_url=args.url, timeout=10) as http:
            health = http.get("/v1/health").json()
            n_users = int(health["store"]["users_indexed"])
            ids = [str(i) for i in rng.sample(range(1, n_users + 1), min(args.users, n_users))]
            ids += [f"bench-new-{run_tag}-{i}" for i in range(args.cold_users)]

            def get(path: str) -> dict:
                # respect the server's rate limit: wait and retry, so 429s are
                # never counted as latency samples
                while True:
                    r = http.get(path)
                    if r.status_code != 429:
                        break
                    time.sleep(float(r.headers.get("Retry-After", "1")))
                r.raise_for_status()
                return r.json()

            res = run_passes(get, ids, args.limit, args.warm_rounds)
            mode = f"HTTP against {args.url}"
    else:
        from fastapi.testclient import TestClient

        from recsys.api.app import create_app

        settings = Settings.from_env()
        if args.redis_url:
            settings = replace(settings, redis_url=args.redis_url)
        # long TTL so warm-pass entries cannot expire mid-run
        settings = replace(
            settings,
            cache_ttl_seconds=max(settings.cache_ttl_seconds, 600),
            rate_limit_reads_per_min=0,  # measuring the service, not the limiter
        )
        app = create_app(settings)
        with TestClient(app) as client:
            c = app.state.container
            known = sorted(c.recommender.index.base_profiles)
            ids = rng.sample(known, min(args.users, len(known)))
            ids += [f"bench-new-{run_tag}-{i}" for i in range(args.cold_users)]
            # make sure no earlier run left warm entries behind
            import asyncio

            if c.redis is not None:
                client.portal.call(c.cache.clear)  # type: ignore[union-attr]
            else:
                asyncio.run(c.cache.clear())

            def get(path: str) -> dict:
                r = client.get(path)
                r.raise_for_status()
                return r.json()

            for u in ids[:5]:  # warm up interpreter / numpy paths without touching measured users' cache
                client.get(f"/v1/recommendations/warmup-{u}?limit={args.limit}")
            res = run_passes(get, ids, args.limit, args.warm_rounds)
            mode = "in-process ASGI" + (" + Redis" if args.redis_url else " + in-memory cache")

    print(
        f"\n**Latency benchmark**: {mode}; {args.users} known + {args.cold_users} cold-start users; "
        f"limit={args.limit}; warm pass repeated {args.warm_rounds}x\n"
    )
    print(
        "| Cache | Requests | Hit rate | p50 (ms) | p95 (ms) | p99 (ms) | server p50 (ms) | server p95 (ms) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label in ("cold", "warm"):
        r = res[label]
        print(
            f"| {label} | {len(r['client'])} | {r['hit_rate'][0]:.0%} | {pct(r['client'], 50):.2f} "
            f"| {pct(r['client'], 95):.2f} | {pct(r['client'], 99):.2f} | {pct(r['server'], 50):.2f} "
            f"| {pct(r['server'], 95):.2f} |"
        )
    print(f"\nSources (cold pass): {res['cold']['sources'][0]}\n")


if __name__ == "__main__":
    main()
