import json
import logging
import time
from collections import Counter
from threading import Lock

from .cost_optimization import TokenBudget


class RequestTimer:
    def __init__(self):
        self.start = time.perf_counter()

    @property
    def elapsed_ms(self):
        return round(1000 * (time.perf_counter() - self.start), 2)


class MetricsCollector:
    def __init__(self):
        self._lock = Lock()
        self._stats = Counter()
        self.budget = TokenBudget()

    def record_request(self, latency_ms, usage, cache_hit=False, error=False):
        with self._lock:
            self.budget.record_usage(
                usage.get("input_tokens", 0), usage.get("output_tokens", 0)
            )
            self._stats.update(
                requests=1,
                errors=int(error),
                elapsed=latency_ms,
                hits=int(cache_hit),
            )
        logging.getLogger("uvicorn.error").info(
            json.dumps({"success": not error, "cached": cache_hit, "ms": latency_ms})
        )

    @property
    def summary(self):
        with self._lock:
            stats = self._stats.copy()
            usage = self.budget.get_stats()
        return {
            "total_requests": stats["requests"],
            "errors": stats["errors"],
            "avg_latency_ms": round(stats["elapsed"] / max(1, stats["requests"]), 2),
            "cache_hits": stats["hits"],
            **usage,
        }
