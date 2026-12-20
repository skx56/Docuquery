import os
import time
from uuid import uuid4

import pytest
from fakeredis import FakeRedis, FakeServer
from redis.exceptions import ConnectionError

from app.cache import ResponseCache, redis_client

MODELS = ("primary", "secondary")
REPLY = ("a response", "primary")


def cache(server, ttl=300, models=MODELS):
    return ResponseCache(FakeRedis(server=server, decode_responses=True), ttl, models)


def test_expiry_and_shared_stats():
    server = FakeServer()
    writer, reader = cache(server), cache(server)
    writer.set("question", REPLY)
    key = writer._make_key("question", "default")
    assert 0 < writer.client.ttl(key) <= 300
    assert reader.get("question") == REPLY
    reader.client.expire(key, 0)
    assert writer.get("question") is None
    assert reader.stats == {"status": "ready", "entries": 0, "hits": 1, "misses": 1}


def test_disabled_cache():
    server = FakeServer()
    enabled, disabled = cache(server), cache(server, ttl=0)
    enabled.set("existing", REPLY)
    assert disabled.get("existing") is None
    disabled.set("new", REPLY)
    assert enabled.get("new") is None
    assert disabled.stats["status"] == "disabled"


def test_thread_and_model_isolation():
    server = FakeServer()
    first = cache(server)
    first.set("question", REPLY, "first")
    assert first.get("question", "other") is None
    assert first.get("question", "first") == REPLY
    assert cache(server, models=("other", "secondary")).get("question", "first") is None
    first.client.set("unrelated", "value")
    assert first.stats["entries"] == 1


@pytest.mark.parametrize("raw", ["bad json", '["one"]', '[null,"model"]'])
def test_invalid_entry_is_a_miss(raw):
    store = cache(FakeServer())
    store.client.set(store._make_key("q", "default"), raw)
    assert store.get("q") is None


def test_outage(monkeypatch):
    store = cache(FakeServer())

    def offline(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(store.client, "execute_command", offline)
    store.set("query", REPLY)
    assert store.get("query") is None
    assert store.stats["status"] == "unavailable"


@pytest.mark.skipif(not os.getenv("TEST_REDIS_URL"), reason="Requires disposable Redis")
def test_real_redis():
    models = (uuid4().hex, "secondary")
    url = os.environ["TEST_REDIS_URL"]
    writer, reader = (ResponseCache(redis_client(url), 1, models) for _ in range(2))
    try:
        writer.set("question", REPLY)
        assert reader.get("question") == REPLY
        assert writer.stats["hits"] == 1
        time.sleep(1.1)
        assert reader.get("question") is None
        assert writer.stats["entries"] == 0
    finally:
        reader.client.delete(
            writer.prefix + "stats", writer._make_key("question", "default")
        )
        writer.close()
        reader.close()
