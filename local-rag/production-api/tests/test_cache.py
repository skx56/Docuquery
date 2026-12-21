import time

from app.cache import ResponseCache


class TestResponseCache:
    def setup_method(self):
        self.cache = ResponseCache(ttl_seconds=2)

    def test_cache_hit_returns_response(self):
        self.cache.set("What is Python?", "A language.")
        assert self.cache.get("What is Python?") == "A language."

    def test_cache_miss_returns_none(self):
        assert self.cache.get("missing") is None

    def test_case_insensitive_matching(self):
        self.cache.set("What is Python?", "A language.")
        assert self.cache.get("what is python?") == "A language."

    def test_ttl_expiration(self):
        self.cache = ResponseCache(ttl_seconds=1)
        self.cache.set("q", "r")
        time.sleep(1.5)
        assert self.cache.get("q") is None

    def test_stats_tracking(self):
        self.cache.set("q", "r")
        self.cache.get("q")
        self.cache.get("missing")
        stats = self.cache.stats
        assert stats["hits"] == 1
        assert stats["misses"] == 1
