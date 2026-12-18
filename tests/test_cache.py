from app.cache import ResponseCache


def test_expired_entry():
    cache = ResponseCache(ttl_seconds=0)
    cache.set("question", "answer")
    assert cache.get("question") is None
    assert cache.stats == {"entries": 0, "hits": 0, "misses": 1}


def test_thread_isolation():
    cache = ResponseCache()
    cache.set("question", "answer", "first")
    assert cache.get("question", "other") is None
    assert cache.get("question", "first") == "answer"
