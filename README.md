# Movie Recommendation Service

[![CI](https://github.com/Hrituparno/Movie-Recommendation-System/actions/workflows/ci.yml/badge.svg)](https://github.com/Hrituparno/Movie-Recommendation-System/actions/workflows/ci.yml)

A two-stage movie recommender with real-time event ingestion, Redis caching, graceful
degradation and a reproducible offline evaluation harness. It is built on the
[MovieLens 25M](https://grouplens.org/datasets/movielens/) catalog (62,423 titles).

**Live demo:** https://movie-recommendation-system-dl7j.onrender.com. It runs on Render's
free tier, so the first visit after a quiet spell waits while the server wakes up (see
"Keeping it awake" below).

The project began as a notebook (kept in [`notebooks/`](notebooks/)). The notebook ran
TF-IDF title/genre search plus a "users who liked this also liked" score for a single
seed title. Its title cleaning and genre TF-IDF features carry over into
`recsys/data/loader.py` and `recsys/store/catalog.py`. Everything else is now a typed,
tested service.

---

## Architecture

```
                         ┌──────────────────────────── API process (FastAPI) ─────────────────────────────┐
 GET /v1/recommendations │                                                                                 │
 ───────────────────────►│  cache lookup  rec:{user}:v{ver}:{genre}:{limit}  ──hit──► response             │
                         │      │ miss                                                                     │
                         │      ▼                                                                          │
                         │  profile = base (offline index) ⊕ delta (profile store)                         │
                         │      │                                                                          │
                         │      ├─ no positive history ──► COLD START                                      │
                         │      │      onboarding genres ⊗ time-decayed trending ─────────► source=cold_start
                         │      ▼                                                                          │
                         │  STAGE 1  candidate_generator  (~2 ms)                                          │
                         │    • co-occurrence: Σ top-K item-item cosine neighbours of recent positives     │
                         │    • ALS: user vector folded in from recent positives · learned item factors    │
                         │    • content: user embedding · item embeddings (genres + era [+ tags/plots])    │
                         │    • cold items: newly added, zero-interaction titles via content similarity    │
                         │    • excludes seen / skipped; optional genre filter  ──► 100 candidates         │
                         │      ▼                                                                          │
                         │  STAGE 2  ranker   (stages 1+2 share one time budget, run in a thread pool) ┐   │
                         │    score = w₁·similarity + w₂·recency + w₃·rating_confidence             │       │
                         │          + w₄·genre_affinity                                             │       │
                         │    MMR re-rank + franchise rules (no sequel back-to-back, ≤2 per series) │       │
                         │      │ ok                                         timeout / exception    │       │
                         │      ▼                                                   ▼               │       │
                         │  cache.set(TTL) ──► source=personalized     cached genre trending ──► source=fallback_trending
                         └─────────────────────────────────────────────────────────────────────────────────┘
 POST /v1/events                 │ validate (pydantic) → SET NX idem:{event_id} → XADD
 ───────────────────────────────►│ duplicate event_id → 200 {"status":"duplicate"}, nothing enqueued
                                 ▼
                    ┌──────── Redis ────────┐          ┌──────────── worker process ─────────────┐
                    │ stream  recsys:events │─────────►│ XREADGROUP → dedupe processed:{event_id} │
                    │ profile:{user} (JSON) │◄─────────│ update seen/skipped/positives/affinity   │
                    │ ver:{user}  rec:*     │◄─────────│ rating|skip → INCR ver:{user} (invalidate)│
                    │ trending:{genre}      │          │ XACK                                     │
                    └───────────────────────┘          └──────────────────────────────────────────┘
       No RECSYS_REDIS_URL → in-memory cache + profile store, and an in-process asyncio queue/worker.
```

### Layout

```
recsys/
  config.py                 env-driven Settings (RECSYS_*), no secrets or absolute paths
  domain.py                 Interaction, Candidate, ScoredItem, UserProfile, enums
  bootstrap.py              loads catalog + interactions, builds the offline index
  container.py              wires Redis or in-memory backends into the services
  cache.py                  async Cache (Redis / memory), key helpers
  data/loader.py            movies.csv + MovieLens ratings.csv loading, franchise keys
  data/synthetic.py         deterministic synthetic interaction log (see "Data")
  store/catalog.py          content embeddings, title TF-IDF, add_movie() for cold items
  store/interactions.py     co-occurrence top-K, popularity, Bayesian ratings, trending, base profiles
  store/profiles.py         online profile deltas (Redis / memory)
  services/candidate_generator.py   stage 1
  services/ranker.py                stage 2 scoring
  services/diversity.py             MMR + franchise / near-duplicate rules
  services/trending.py              time-decayed trending + cold-start blend
  services/recommender.py           pure synchronous pipeline (used by API and eval)
  services/serving.py               cache, timeout budget, fallback
  events/queue.py           Redis Streams queue + in-process asyncio queue
  events/processor.py       event → profile update + cache invalidation
  events/worker.py          standalone worker entrypoint
  api/app.py, api/schemas.py
eval/run_eval.py            offline evaluation (time-based holdout)
eval/benchmark_latency.py   p50/p95 latency, cache cold vs warm
scripts/seed.py             writes sample data
tests/                      unit + integration tests (memory and fake-Redis backends)
```

---

## Quick start

### Docker (API + worker + Redis + seeded data)

```bash
docker compose up --build
curl localhost:8000/v1/health
```

`seed` writes a synthetic `ratings.csv` into a volume (it skips this if the file
already exists). `api` loads it and publishes trending lists to Redis. `worker` then
consumes the event stream.

### Local

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # CI and Render use Python 3.12
pip install -r requirements-dev.txt
python -m scripts.build_model    # optional: prebuild the model for ~1 s starts
uvicorn --factory recsys.api.app:create_app --reload          # in-memory mode, no Redis needed
# with Redis and a separate worker:
export RECSYS_REDIS_URL=redis://localhost:6379/0 RECSYS_EMBEDDED_WORKER=false
uvicorn --factory recsys.api.app:create_app &
python -m recsys.events.worker
```

All settings are environment variables; see [`.env.example`](.env.example).

Dependencies are pinned. `requirements.txt` and `requirements-dev.txt` are generated from
the `*.in` files; to upgrade, edit the `.in` file and run
`uv pip compile requirements.in --python-version 3.12 -o requirements.txt`, then run the
tests.

---

## Live demo page

`GET /` serves a single-page demo (`recsys/web/index.html`, no build step) on top of the same API.
Visitors can:

- start as a brand-new guest (id kept in their browser) and get **cold-start** picks,
  then pick genres for onboarding;
- search titles (the original notebook's TF-IDF title search) and rate them 1–5★, or
  skip them. Each action is a `POST /v1/events`, and the list turns **personalized**
  within a second;
- explore as an existing MovieLens user;
- open "Why this?" on any card for the score breakdown, and see the source label and
  latency per request;
- watch a title's **trailer**. With `RECSYS_TMDB_API_KEY` set, the official YouTube
  trailer is found via TMDB and plays inside the page (youtube-nocookie embed), and
  posters appear on the cards. Without a key, the button opens a YouTube search for
  the title's official trailer. Only trailers are linked; the site never hosts or
  streams films.

Extra endpoints behind the page: `GET /v1/movies/search?q=`, `GET /v1/movies/{id}` (with
trailer info and plot overview), `GET /v1/movies/{id}/similar` ("More like this":
co-occurrence blended with content similarity, at most two per series, optionally hiding
what `user_id` already rated), `GET /v1/moods` and `?mood=` on recommendations (fixed genre
recipes such as feel-good or mind-bending, applied as a filter after ranking),
`GET /v1/stats` (model settings, offline eval and live traffic for the "How it works"
page), `GET /v1/users/{id}/profile`, `GET /v1/genres`, `GET /v1/demo/users`.

The page itself is one HTML file with a dark "picture house" theme and a light one, a
movie page with the trailer, a "why this pick" breakdown (each ranking signal times its
weight) and "More like this", plus a "How it works" view. Its two fonts (Big Shoulders
Display, Instrument Sans; SIL OFL) are served from `/fonts`, so the page loads nothing
from third-party CDNs besides TMDB posters and YouTube embeds.

### Deploying (Render, free)

`render.yaml` describes a free web service and a free Key Value (Redis) instance in the
same region.

- **Build:** `python -m scripts.fetch_movielens` downloads the **MovieLens latest-small**
  ratings (100k ratings, 610 users) and `links.csv` from GroupLens. They're fetched
  during the build, not committed, because the MovieLens licence doesn't allow
  redistribution. The same step then prebuilds the model into `artifacts/model.pkl`.
  At start, the server loads that file if its fingerprint (data files, model
  settings, library versions) still matches; otherwise it rebuilds in memory. If the
  download fails, the service uses synthetic data, and `/v1/health` →
  `store.data_source` says which dataset is live.
- **Redis:** keeps guest profiles, caches, the event stream and the guest-token signing
  secret across restarts. The secret is created inside Redis on first start, so it never
  appears in config. Eviction is `volatile-lru`: only keys with a TTL can be evicted. If
  Redis is unreachable at start, the app runs in memory and `/v1/health` reports
  `redis: unreachable_at_start`. If Redis drops later, health turns `degraded` with a
  200: reads keep working, and writes return 503.
- **TMDB (optional):** set `RECSYS_TMDB_API_KEY` in the Render dashboard (a free key
  from themoviedb.org; never commit it). The build then runs `scripts.fetch_tmdb` for
  every MovieLens title and writes `data/tmdb.csv`, which holds the film series
  (collection), plot overview, poster and official YouTube trailer for each title. With
  that file present, trailers play inside the page and posters show without any TMDB
  call at request time. Collections join the franchise rules, and overviews can feed the
  content embedding. The fetch adds a few minutes to each build; without a key it is
  skipped. themoviedb.org is blocked on some Indian networks (notably Jio); sign up from
  another network if the site won't load. Render's servers can reach it either way.
- **Posters on every network:** posters are served from this app's own `/img/...`
  route, which fetches each one from TMDB once and caches it (browsers then keep it for
  30 days). image.tmdb.org is blocked on some networks, notably Jio in India, so linking
  to it directly broke posters there. `RECSYS_PROXY_POSTERS=false` links directly.
- **Trailers that won't play:** YouTube removes videos or blocks them from embedding
  over time. The build keeps up to four trailers per film (best first) and the page
  uses YouTube's player API to move to the next one when a video errors; when none
  play, it offers YouTube search instead of "Video unavailable".
- **Wikidata trailers (no key):** every build also runs `scripts.fetch_wikidata`, which
  asks Wikidata for YouTube videos attached to films and matches them to MovieLens by
  IMDb id. Most of those videos are full films, so it keeps only ones marked as trailers
  (the "trailer" role, or a "trailer"/"teaser" title) and under 10 minutes. These play
  inside the page for titles TMDB has no trailer for; the rest keep the YouTube search
  link. Coverage is partial and skews to well-known films; CI reports it on every run.
  Set `RECSYS_WIKIDATA_TRAILERS=false` to turn it off.

### Keeping it awake (optional)

`.github/workflows/keepalive.yml` pings `/v1/health` every 10 minutes from 08:30 to
23:30 IST. It is off until you add a repository variable `KEEPALIVE_URL` (Settings →
Secrets and variables → Actions → Variables) holding the site's address. Render's free
plan gives 750 instance-hours a month, **shared by every free service in the workspace**.
This schedule uses about 465 of them, so leave it off if other free services need the
hours.

### CI

`.github/workflows/ci.yml` runs on every push to `main`, `feat/**` and `fix/**`, and on
every pull request:

- ruff lint and format check, then the full test suite (Python 3.12);
- the offline eval **and the tuning search** on real MovieLens latest-small data, with
  the result tables (and any errors) in the run's public summary and as an artifact. If
  `eval/baseline.json` exists, a drop of more than 5% in Recall@20 or NDCG@10 fails the
  build. Save a good run's `eval-results.json` there to turn the check on. The baseline from the tuned defaults is committed, so the check is active;
- a Docker build and smoke test of the image.

## Data

`data/movies.csv` (MovieLens 25M catalog) is in the repo. The 25M-row `ratings.csv` is
not. Put the real file at `data/ratings.csv` (or set `RECSYS_RATINGS_PATH`) and the
service and eval use it. `RECSYS_MAX_USERS` subsamples users on a small machine.

Without a ratings file, a **deterministic synthetic log** (`recsys/data/synthetic.py`)
is generated on top of the real catalog. It has Zipf popularity, latent taste clusters
with cluster-specific "cult" titles, franchise binge-watching, and timestamps. These
give each strategy something real to find. The synthetic numbers are good for
comparing strategies and catching regressions. They say nothing about real-world
quality: **re-run the eval on real MovieLens data before quoting results.**

---

## API

### `GET /v1/recommendations/{user_id}?limit=10&genre=Comedy`

```bash
curl "localhost:8000/v1/recommendations/42?limit=2"
```
Real response from the seeded synthetic data:
```json
{
  "user_id": "42",
  "source": "personalized",
  "items": [
    {
      "movie_id": 91634,
      "title": "G.I. Joe: The Revenge of Cobra (1984)",
      "genres": ["Action", "Animation"],
      "score": 0.6907,
      "breakdown": {"similarity": 0.6657, "recency": 0.1575, "rating_confidence": 0.8189,
                    "genre_affinity": 0.7975, "mmr_penalty": 0.0}
    },
    {
      "movie_id": 117877,
      "title": "The Rabbi's Cat (Le chat du rabbin) (2011)",
      "genres": ["Adventure", "Animation"],
      "score": 0.6717,
      "breakdown": {"similarity": 0.6135, "recency": 0.5484, "rating_confidence": 0.7767,
                    "genre_affinity": 0.8059, "mmr_penalty": 0.4962}
    }
  ],
  "latency": {"total_ms": 5.26, "cache_hit": false, "candidate_ms": 2.37, "rank_ms": 2.742, "candidates": 100}
}
```

Personalised items also carry `"because": {"movie_id": …, "title": …}`: the liked title
that best explains the pick, scored by co-occurrence, ALS factor similarity and content
similarity, weighted by how recently it was liked. The page shows it as "Because you
liked X". `because` is omitted when no liked title is a clear driver.

`source` is one of `personalized`, `cold_start` or `fallback_trending`. Cold-start items
carry a `{genre_match, trending}` breakdown instead. Null fields (such as `genre` when no
filter is given) are omitted. When the pipeline blows its time budget,
the response includes `"timed_out": true`; when every pipeline worker is already busy it
includes `"busy": true`. Both are served from cached trending. An unknown `genre` returns `422`.

### `POST /v1/events`

```bash
curl -X POST localhost:8000/v1/events -H 'content-type: application/json' -d '{
  "event_id": "c0ffee-0001", "user_id": "42", "movie_id": 2054,
  "event_type": "rating", "rating": 4.5
}'
# 202 {"event_id":"c0ffee-0001","status":"accepted"}
# same event_id again -> 200 {"event_id":"c0ffee-0001","status":"duplicate"}
```

| event_type | effect on profile                                   | invalidates cache |
|------------|-----------------------------------------------------|-------------------|
| `view`     | marks watched (excluded), positive seed, +affinity  | no (filtered on read) |
| `click`    | +½ affinity                                         | no                |
| `skip`     | excluded, −affinity                                 | **yes**           |
| `rating`   | watched; seed if ≥ 4; affinity += rating − mean     | **yes**           |

`rating` must be present only for `event_type=rating` (0.5–5.0). Unknown fields or
movie ids return `422`. Idempotency works at two layers, both scoped per user
(`{user_id}:{event_id}`): `SET NX` on ingest, and a `processed:` check in the worker,
because streams deliver at least once.

### `POST /v1/guests`

Issues a guest id and its write token: `201 {"user_id": "guest-3f9a…", "token": "…"}`.
With `RECSYS_DEMO_MODE=true` (the public demo), `POST /v1/events` and
`PUT /preferences` need that guest id plus the token in an `X-Guest-Token` header.
Anything else gets `403`, so MovieLens dataset users are read-only. Tokens are an
HMAC of the id signed with `RECSYS_GUEST_SECRET`; no server-side storage is needed.

### `PUT /v1/users/{user_id}/preferences`

Stores onboarding genres for cold-start users: `{"genres": ["Sci-Fi", "Animation"]}`.

### `GET /v1/health`

Reports the catalog/index status, data source, trailer mode, demo mode, Redis
(`ok | down | not_configured | unreachable_at_start`), and the queue backend and depth.
It returns `503` only when the model itself is broken. A Redis outage reports
`"status": "degraded"` with a 200, because the instance can still serve.

### `GET /metrics`

Prometheus text format. Exposes:

- counters for responses by `source`, cache hits, pipeline timeouts, `busy` sheds,
  pipeline errors, events by status and type, and 429s by limiter;
- a latency histogram for `GET /v1/recommendations`;
- gauges for queue depth, busy pipeline workers and in-memory profiles.

A rising `recsys_recommendations_total{source="fallback_trending"}` is the first sign of
an undersized CPU or a too-tight `RECSYS_PIPELINE_TIMEOUT_MS`.

### Security headers

Every response carries `X-Content-Type-Options`, `Referrer-Policy` and
`Permissions-Policy`. The demo page also gets a Content-Security-Policy that allows only
itself, YouTube-nocookie embeds and TMDB images. The page can still be framed, so a
portfolio site can embed it.

### Abuse limits

| Protection | Default | Setting |
| --- | --- | --- |
| Reads per IP (recommendations, search, movie, profile) | 300/min | `RECSYS_RATE_LIMIT_READS_PER_MIN` |
| Writes per IP (events, preferences) | 60/min | `RECSYS_RATE_LIMIT_WRITES_PER_MIN` |
| New guests per IP | 10/min | `RECSYS_RATE_LIMIT_GUESTS_PER_MIN` |
| Profiles kept in memory (LRU) | 5,000 | `RECSYS_MAX_PROFILES` |
| Seen + skipped titles stored per user | 2,000 | `RECSYS_MAX_ITEMS_PER_USER` |

Limited requests get `429` with `Retry-After`. Set `RECSYS_TRUST_PROXY=true` behind a
proxy such as Render, so the client IP is read from `X-Forwarded-For`. Redis-backed
profiles expire 30 days after their last write.

---

## Ranking details

| signal | definition |
|---|---|
| similarity | 0.4 · co-occurrence + 0.3 · ALS score + 0.3 · content cosine, each normalised (`RECSYS_SIM_MIX_*`, tuned) |
| recency | `exp(−ln2 · age_years / 15)` on release year |
| rating_confidence | Bayesian mean rating (prior weight 20) minus an uncertainty term of 1/√(n+1) stars, mapped to [0, 1]. Unrated titles score below almost every rated one, so "unknown" never beats "known good" |
| genre_affinity | cosine(user genre affinity, item genres), mapped to [0, 1] |

Default weights are `0.786 / 0.029 / 0.125 / 0.06` (similarity / recency / rating
confidence / genre affinity). They were tuned on real MovieLens data with `eval/tune.py`
(below), which CI reruns on every push.

Stage 1 fills the 100-candidate pool from three routes: co-occurrence (50%, top 200
neighbours per title), ALS (30%) and content (20%). All three draw only from titles with
at least one interaction; newly added zero-interaction titles get up to 5 reserved
`cold_item` slots instead.

**ALS** is implicit-feedback alternating least squares (Hu, Koren & Volinsky), in numpy:
48 factors, 10 iterations, regularisation 0.1, confidence α = 20. It is trained at build
time and stored in the model file. At request time the user's vector is *folded in*
from their recent positives with one 48×48 solve. Dataset users, guests after a single
rating, and anyone whose history just changed are therefore all served from the same
model. It is skipped above `RECSYS_ALS_MAX_INTERACTIONS` (3M; the 25M dataset needs a
compiled library). Set `RECSYS_ALS_FACTORS=0` to turn it off.

**Content** is genres plus decade, and optionally free text: MovieLens user tags
(`tags.csv`, downloaded with the ratings) and TMDB plot overviews, as TF-IDF reduced to
32 dimensions by SVD, weight 0.15 (`RECSYS_CONTENT_TEXT_WEIGHT`). The tuner tried 0, 0.15
and 0.3, and 0.15 won on validation. Without a tags or TMDB file the weight has no
effect.

Stages 1 and 2 run together in a bounded thread pool, under one time budget
(`RECSYS_PIPELINE_TIMEOUT_MS`, default 50 ms; `render.yaml` sets 400 ms for the free
plan's shared CPU). The event loop never waits on model code. When all workers are busy,
requests skip the queue and get cached trending immediately.

Diversity uses MMR (`λ = 0.75`) on `max(content cosine, title TF-IDF cosine)` with
three hard rules:

1. The same franchise never appears back to back.
2. At most 2 titles per franchise. This cap is relaxed only if the list can't be
   filled otherwise; rule 1 is never relaxed.
3. Titles count as one franchise when the title heuristic (`Toy Story 2` → `toy
   story`, `Harry Potter and the …` → `harry potter`), a multi-word key prefix, or
   title cosine ≥ 0.6 links them.

---

## Tests

```bash
pytest -q          # 114 tests, ~65 s
ruff check .
```

Integration tests run every API test against **both** backends: in-memory with the
in-process queue, and fakeredis with Redis Streams. Coverage includes:

- cold-start users (trending blend, onboarding genres, genre filter, exclusions) and
  cold-start items (a newly added zero-interaction title retrieved via the content
  route and scored with a prior)
- duplicate `event_id` → `200 duplicate`, profile updated exactly once; worker
  redelivery dedupe
- the diversity rules (franchise keys, cap relaxation, near-duplicate titles,
  property check over 40 users' API responses)
- a ranker forced past the budget → `fallback_trending`, genre-matched, served from the
  cached trending lists, never a 500, and fallbacks not cached; the event loop keeps
  serving while a slow pipeline runs; a saturated pool answers instantly with `busy`
- ALS on a toy two-group dataset, the ALS route plus explanations in candidates and API
  responses (cached too), ALS switched off, guests personalised after one rating; text
  features, TMDB collections as franchises, the TMDB fetch (mocked), prefetched trailers
  without a key, metadata in the model fingerprint, and the tuner end to end
- prebuilt model round trip, stale and corrupt artifacts rebuilt, Redis outage mid-run
  (degraded health, reads served, clean 503 on writes), unreachable Redis at start
  (in-memory fallback), guest tokens valid across a restart via Redis, `/metrics`,
  security headers, eval baseline check
- demo-mode guest tokens (forged, stolen and dataset-user writes rejected), per-user
  event ids, 429 rate limiting, LRU profile cap and per-user item cap
- unrated titles scoring below rated ones, typo-tolerant search (`toystory`, `avengrs`)
  and stop-word queries returning nothing
- cache hit/miss, invalidation on skip/rating, seen-filtering of cached lists,
  request validation, health

---

## Offline evaluation

```bash
python -m eval.run_eval                                    # synthetic, seed 42
python -m eval.run_eval --ratings data/ratings.csv --max-users 20000 --json eval/results.json
```

Strategies compared: popularity, ALS only, candidate generator only (all three
retrievers blended), and the full two-stage pipeline.

### Tuning

```bash
python -m eval.tune --ratings data/ratings.csv --json tuned.json
```

`eval/tune.py` uses two nested time splits. Each user's last 5 interactions are the test
set, the 5 before those are the validation set, and the rest is training. The search
covers the stage-1 similarity mix, then ranker weights (24 random samples), then the MMR
λ, and the content text weight when tags or TMDB text exist. The objective is
Recall@20 + NDCG@10 on validation only. The winner is then rebuilt on the full training
split and compared with the defaults on the untouched test split. The script prints the
`RECSYS_*` settings to adopt. CI runs it on every push.

The holdout is time-based: each user's interactions are sorted by timestamp, and the
**last 5** are held out (users need ≥ 5 training interactions). Relevant items are
held-out titles rated ≥ 4. Co-occurrence, popularity, trending and rating priors are
built from the training split only.

<!-- EVAL_TABLE_START -->
**Real data: MovieLens latest-small** (610 users, 100,836 ratings; 542 users with a
positive in their last 5). Current tuned defaults, CI run of 18 Dec 2026; these numbers
are also the regression baseline in `eval/baseline.json`.

| Strategy | Recall@20 | NDCG@10 | Coverage (catalog) | Coverage (active items) | Consecutive same-franchise |
|---|---:|---:|---:|---:|---:|
| Popularity baseline | 0.0845 | 0.0396 | 0.27% | 1.80% | 0.37% |
| ALS only | 0.1738 | 0.0685 | 1.91% | 12.77% | 0.62% |
| Candidate generator only (3 retrievers blended) | 0.1981 | 0.0850 | 2.51% | 16.78% | 0.88% |
| **Two-stage + diversity re-rank (served)** | **0.1974** | **0.0805** | 2.32% | 15.51% | **0.00%** |

Effect of tuning on the full pipeline, on the untouched test split:

| Two-stage pipeline | Recall@20 | NDCG@10 |
|---|---:|---:|
| Before tuning | 0.1847 | 0.0819 |
| Tuned (current defaults) | 0.1974 | 0.0805 |
<!-- EVAL_TABLE_END -->

Reading the tables: every personalised strategy beats popularity by more than 2× on
Recall@20. Blending three retrievers beats any one of them alone. Tuning lifted the
served pipeline's Recall@20 by 6.9%, with NDCG@10 about level; the tuner also turned on
the user-tag text features (weight 0.15). The final ranking and diversity stage now
costs almost nothing in recall against the blended candidates, but somewhat more in
NDCG@10 (0.0805 vs 0.0850). In exchange, no list ever shows two films from the same
series back to back, against 0.88% of adjacent pairs without it. A learned ranker
(LightGBM on the same features) is the natural next step to close that NDCG gap.
"Coverage (catalog)" is measured against all 62k titles; "active items" counts only
titles with at least one training interaction. Numbers from a different split or
dataset are not comparable with these.

---

## Latency benchmark

```bash
python -m eval.benchmark_latency                                  # in-process, in-memory cache
python -m eval.benchmark_latency --redis-url redis://localhost:6379/0
python -m eval.benchmark_latency --url http://localhost:8000      # against docker compose
```

The cold pass is each user's first request (a cache miss); the warm pass repeats the
same requests 3×. "Server" columns are the service's own `latency.total_ms`.

<!-- LATENCY_TABLE_START -->
Measured over HTTP against a local uvicorn API, a standalone worker and Redis 7. 300
known + 50 cold-start users, `limit=10`, 2-core sandbox. **Replace with your own run.**

| Cache | Requests | Hit rate | p50 (ms) | p95 (ms) | p99 (ms) | server p50 (ms) | server p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold | 350 | 0% | 4.01 | 4.64 | 5.37 | 3.06 | 3.54 |
| warm | 1050 | 100% | 1.04 | 1.27 | 1.77 | 0.29 | 0.36 |
<!-- LATENCY_TABLE_END -->

On Render's free plan the CPU is a fraction of a core. Measured live on 18 Dec 2026,
before the Phase 1 and 2 changes: uncached requests took 125–300 ms, and waking from
sleep took about 80 s (about 30 s to start Python, about 40 s to build the model). The
prebuilt model removes most of the second part. Re-measure after a deploy with
`python -m eval.benchmark_latency --url https://movie-recommendation-system-dl7j.onrender.com`;
it waits out 429s instead of counting them.

---

## Known limitations / next steps

- The free Key Value plan has no disk persistence: if Render restarts the Redis instance
  itself, guest profiles are lost (the dataset and model are not affected).
- The offline index (co-occurrence, trending) is built at deploy time. Online events
  update user profiles but not item-item statistics. Rebuild periodically or move
  to an incremental co-occurrence store.
- One worker per stream is assumed for profile read-modify-write. To scale out,
  partition the stream by `user_id` or use a Lua/`WATCH` update.
- A pipeline job that blows the budget keeps running until it finishes. Its slot stays
  taken meanwhile, so a saturated pool sheds load to trending instead of queueing. A
  process pool would allow hard cancellation.
- Text features are TF-IDF + SVD, not a neural sentence encoder: a small model such as
  MiniLM would capture plot similarity better, but it needs ~500 MB of RAM, more than
  the free plan has.
- Guests' ratings update their own profiles immediately, but co-occurrence, ALS item
  factors and trending are only rebuilt on deploy. A nightly rebuild that folds logged
  events into training needs a scheduled job (not free on Render), or a GitHub Actions
  schedule calling a deploy hook.
