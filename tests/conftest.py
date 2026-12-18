from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import replace

import fakeredis
import pytest
from fastapi.testclient import TestClient

from recsys.api.app import create_app
from recsys.bootstrap import build_index
from recsys.config import Settings
from recsys.container import Container, build_container
from recsys.data.loader import load_movies
from recsys.data.synthetic import generate_interactions
from recsys.services.recommender import Recommender
from recsys.store.catalog import Catalog


@pytest.fixture(scope="session")
def settings() -> Settings:
    return replace(Settings(), synthetic_users=300, redis_url="")


@pytest.fixture(scope="session")
def movies(settings: Settings):
    return load_movies(settings.movies_path)


@pytest.fixture(scope="session")
def interactions(movies, settings: Settings):
    return generate_interactions(movies, settings.synthetic_users, settings.synthetic_seed)


@pytest.fixture(scope="session")
def shared_recommender(movies, interactions, settings: Settings) -> Recommender:
    catalog = Catalog(movies)
    return Recommender(catalog, build_index(settings, catalog, interactions), settings)


@pytest.fixture()
def recommender(movies, interactions, settings: Settings) -> Recommender:
    """Fresh instance for tests that mutate the catalog."""
    catalog = Catalog(movies)
    return Recommender(catalog, build_index(settings, catalog, interactions), settings)


def _client(settings: Settings, rec: Recommender, redis=None) -> Iterator[TestClient]:
    def factory(s: Settings) -> Container:
        return build_container(s, rec, redis=redis)

    app = create_app(settings, container_factory=factory)
    with TestClient(app) as c:
        yield c


@pytest.fixture(params=["memory", "redis"])
def client(request, settings: Settings, shared_recommender: Recommender) -> Iterator[TestClient]:
    """API client against both backends: in-memory + in-process queue, and
    (fake) Redis cache/profile store + Redis Streams queue."""
    redis = fakeredis.FakeAsyncRedis() if request.param == "redis" else None
    yield from _client(settings, shared_recommender, redis)


@pytest.fixture()
def memory_client(settings: Settings, shared_recommender: Recommender) -> Iterator[TestClient]:
    yield from _client(settings, shared_recommender)


def wait_until(pred: Callable[[], bool], timeout: float = 3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def known_user(rec: Recommender) -> str:
    for uid, p in sorted(rec.index.base_profiles.items(), key=lambda kv: int(kv[0])):
        if len(p.recent_positive) >= 5:
            return uid
    raise AssertionError("no user with history")
