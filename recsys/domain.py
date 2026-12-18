"""Plain domain types shared by every layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EventType(str, Enum):
    VIEW = "view"
    CLICK = "click"
    SKIP = "skip"
    RATING = "rating"


class Source(str, Enum):
    PERSONALIZED = "personalized"
    COLD_START = "cold_start"
    FALLBACK_TRENDING = "fallback_trending"


# Events that change what a user should see *now*; they invalidate cached lists.
HIGH_SIGNAL_EVENTS = frozenset({EventType.RATING, EventType.SKIP})


@dataclass(frozen=True)
class Interaction:
    user_id: str
    movie_id: int
    rating: float | None
    timestamp: float  # unix seconds
    event_type: EventType = EventType.RATING


@dataclass
class Candidate:
    movie_id: int
    similarity: float  # stage-1 retrieval score, normalised to [0, 1]
    route: str  # "cooccurrence" | "als" | "content" | "cold_item" | "trending"
    because: int | None = None  # the liked title that contributed most


@dataclass
class ScoredItem:
    movie_id: int
    score: float
    breakdown: dict[str, float] = field(default_factory=dict)
    because: int | None = None


@dataclass
class UserProfile:
    """Everything the online path knows about a user.

    ``recent_positive`` is ordered oldest -> newest.
    """

    user_id: str
    seen: set[int] = field(default_factory=set)
    skipped: set[int] = field(default_factory=set)
    recent_positive: list[int] = field(default_factory=list)
    genre_affinity: dict[str, float] = field(default_factory=dict)
    onboarding_genres: list[str] = field(default_factory=list)

    @property
    def has_history(self) -> bool:
        return bool(self.recent_positive) or bool(self.seen)

    def merged_with(self, delta: UserProfile) -> UserProfile:
        aff = dict(self.genre_affinity)
        for g, v in delta.genre_affinity.items():
            aff[g] = aff.get(g, 0.0) + v
        recent = [m for m in self.recent_positive if m not in delta.recent_positive]
        recent += delta.recent_positive
        return UserProfile(
            user_id=self.user_id,
            seen=self.seen | delta.seen,
            skipped=self.skipped | delta.skipped,
            recent_positive=recent,
            genre_affinity=aff,
            onboarding_genres=delta.onboarding_genres or self.onboarding_genres,
        )
