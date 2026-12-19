"""Minimal Prometheus-format metrics (no extra dependency).

Exposed at ``GET /metrics``. Counters and one latency histogram, labelled by
recommendation source, so the fallback rate and timeouts are visible at a
glance: ``recsys_recommendations_total{source="fallback_trending"}``.
"""

from __future__ import annotations

import threading
from collections import defaultdict

LATENCY_BUCKETS_MS = (5, 10, 25, 50, 100, 250, 500, 1000, 2500)


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._hist_counts = [0] * (len(LATENCY_BUCKETS_MS) + 1)
        self._hist_sum = 0.0
        self._hist_n = 0
        self._help: dict[str, str] = {}

    def inc(self, name: str, help_text: str, value: float = 1.0, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._help.setdefault(name, help_text)
            self._counters[key] += value

    def observe_latency(self, ms: float) -> None:
        with self._lock:
            for i, bound in enumerate(LATENCY_BUCKETS_MS):
                if ms <= bound:
                    self._hist_counts[i] += 1
                    break
            else:
                self._hist_counts[-1] += 1
            self._hist_sum += ms
            self._hist_n += 1

    def counter(self, name: str) -> dict[str, float]:
        """{label-string: value} for one counter, e.g. {"source=personalized": 3}."""
        with self._lock:
            return {
                ",".join(f"{k}={v}" for k, v in labels): value
                for (n, labels), value in self._counters.items()
                if n == name
            }

    def latency_quantile(self, q: float) -> float | None:
        """Upper bucket bound holding the q-quantile (None before any request)."""
        with self._lock:
            if self._hist_n == 0:
                return None
            target, cumulative = q * self._hist_n, 0
            for bound, count in zip(LATENCY_BUCKETS_MS, self._hist_counts, strict=False):
                cumulative += count
                if cumulative >= target:
                    return float(bound)
            return float("inf")

    def latency_mean(self) -> float | None:
        with self._lock:
            return self._hist_sum / self._hist_n if self._hist_n else None

    def render(self, gauges: dict[str, tuple[str, float]] | None = None) -> str:
        lines: list[str] = []
        with self._lock:
            names = sorted({n for n, _ in self._counters})
            for name in names:
                lines.append(f"# HELP {name} {self._help[name]}")
                lines.append(f"# TYPE {name} counter")
                for (n, labels), value in sorted(self._counters.items()):
                    if n != name:
                        continue
                    lab = ",".join(f'{k}="{v}"' for k, v in labels)
                    lines.append(f"{name}{{{lab}}} {value:g}" if lab else f"{name} {value:g}")
            h = "recsys_recommendation_latency_ms"
            lines.append(f"# HELP {h} Server-side latency of GET /v1/recommendations")
            lines.append(f"# TYPE {h} histogram")
            cumulative = 0
            for bound, count in zip(LATENCY_BUCKETS_MS, self._hist_counts, strict=False):
                cumulative += count
                lines.append(f'{h}_bucket{{le="{bound}"}} {cumulative}')
            lines.append(f'{h}_bucket{{le="+Inf"}} {self._hist_n}')
            lines.append(f"{h}_sum {self._hist_sum:.3f}")
            lines.append(f"{h}_count {self._hist_n}")
        for name, (help_text, value) in (gauges or {}).items():
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name} {value:g}")
        return "\n".join(lines) + "\n"
