"""Typed request/response models for the REST API."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from recsys.domain import EventType, Source

ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,64}$"


class EventIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
    user_id: str = Field(..., pattern=ID_PATTERN)
    movie_id: int = Field(..., ge=1)
    event_type: EventType
    rating: float | None = Field(default=None, ge=0.5, le=5.0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _rating_matches_type(self) -> EventIn:
        if self.event_type is EventType.RATING and self.rating is None:
            raise ValueError("rating is required when event_type == 'rating'")
        if self.event_type is not EventType.RATING and self.rating is not None:
            raise ValueError("rating is only allowed when event_type == 'rating'")
        return self


class EventAck(BaseModel):
    event_id: str
    status: Literal["accepted", "duplicate"]


class PreferencesIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    genres: list[str] = Field(..., min_length=1, max_length=10)


class PreferencesOut(BaseModel):
    user_id: str
    genres: list[str]
    ignored: list[str] = []


class BecauseOut(BaseModel):
    movie_id: int
    title: str


class RecommendedItem(BaseModel):
    movie_id: int
    title: str
    genres: list[str]
    score: float
    breakdown: dict[str, float]
    because: BecauseOut | None = None  # "Because you liked <title>"


class LatencyInfo(BaseModel):
    model_config = ConfigDict(extra="allow")
    total_ms: float
    cache_hit: bool
    candidate_ms: float | None = None
    rank_ms: float | None = None
    timed_out: bool | None = None


class RecommendationsOut(BaseModel):
    user_id: str
    source: Source
    genre: str | None
    mood: str | None = None
    items: list[RecommendedItem]
    latency: LatencyInfo


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    store: dict[str, object]
    redis: Literal["ok", "down", "not_configured", "unreachable_at_start"]
    queue: dict[str, object]


class MovieOut(BaseModel):
    movie_id: int
    title: str
    year: int | None
    genres: list[str]


class TrailerOut(BaseModel):
    youtube_id: str | None
    youtube_search_url: str
    imdb_url: str | None
    tmdb_url: str | None
    poster_url: str | None
    source: Literal["tmdb", "wikidata", "search"]
    alternates: list[str] = []


class MovieDetailOut(MovieOut):
    trailer: TrailerOut
    overview: str | None = None


class SimilarItem(MovieOut):
    score: float
    reason: Literal["watched_together", "similar_content"]


class MoodOut(BaseModel):
    key: str
    label: str
    blurb: str
    genres: list[str]
    excludes: list[str]


class StatsOut(BaseModel):
    model: dict[str, object]
    evaluation: dict[str, object] | None
    live: dict[str, object]


class UserProfileOut(BaseModel):
    user_id: str
    is_new: bool
    onboarding_genres: list[str]
    recent_likes: list[MovieOut]
    seen_count: int
    skipped_count: int


class GuestOut(BaseModel):
    user_id: str
    token: str
