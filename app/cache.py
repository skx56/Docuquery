"""Shared, expiring chat replies. Redis outages bypass caching."""

import hashlib
import json
import logging

from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

logger = logging.getLogger(__name__)


def redis_client(url: str) -> Redis:
    return Redis.from_url(
        url,
        socket_connect_timeout=0.4,
        socket_timeout=0.4,
        retry=Retry(NoBackoff(), 0),
        decode_responses=True,
    )


class ResponseCache:
    def __init__(self, client: Redis, ttl_seconds: int, models: tuple[str, str]):
        self.client = client
        self.ttl = ttl_seconds
        self.prefix = f"docuquery:chat:v1:{models[0]}:{models[1]}:"

    def _make_key(self, query, thread_id):
        data = json.dumps([thread_id, query.strip()])
        return self.prefix + "reply:" + hashlib.sha256(data.encode()).hexdigest()

    def get(self, query, thread_id="default") -> tuple[str, str] | None:
        if not self.ttl:
            return None
        reply = None
        try:
            raw = self.client.get(self._make_key(query, thread_id))
            if raw is not None:
                try:
                    value = json.loads(raw)
                    if (
                        isinstance(value, list)
                        and len(value) == 2
                        and all(isinstance(v, str) for v in value)
                    ):
                        reply = (value[0], value[1])
                except (ValueError, RecursionError):
                    logger.warning("Skipping invalid cached reply")
            self.client.hincrby(self.prefix + "stats", "hits" if reply else "misses", 1)
        except (RedisError, UnicodeError):
            logger.warning("Redis read unavailable")
        return reply

    def set(self, query, response: tuple[str, str], thread_id="default"):
        if not self.ttl:
            return
        try:
            self.client.set(
                self._make_key(query, thread_id), json.dumps(response), ex=self.ttl
            )
        except RedisError:
            logger.warning("Redis write unavailable")

    @property
    def stats(self):
        if not self.ttl:
            return {"status": "disabled", "entries": 0, "hits": 0, "misses": 0}
        try:
            hits, misses = self.client.hmget(self.prefix + "stats", ["hits", "misses"])
            entries = sum(
                1
                for _ in self.client.scan_iter(match=self.prefix + "reply:*", count=256)
            )
            return {
                "status": "ready",
                "entries": entries,
                "hits": int(hits or 0),
                "misses": int(misses or 0),
            }
        except (RedisError, ValueError):
            return {
                "status": "unavailable",
                "entries": None,
                "hits": None,
                "misses": None,
            }

    def close(self):
        self.client.close()
