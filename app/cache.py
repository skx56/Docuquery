import hashlib
import json
from threading import Lock

from cachetools import TTLCache


class ResponseCache:
    def __init__(self, ttl_seconds=300):
        self._cache = TTLCache(512, ttl=ttl_seconds)
        self._lock = Lock()
        self._hits = self._misses = 0

    @staticmethod
    def _make_key(query, thread_id):
        data = json.dumps([thread_id, query.strip()])
        return hashlib.sha256(data.encode()).digest()

    def get(self, query, thread_id="default"):
        with self._lock:
            value = self._cache.get(self._make_key(query, thread_id))
            if value is None:
                self._misses += 1
            else:
                self._hits += 1
            return value

    def set(self, query, response, thread_id="default"):
        with self._lock:
            self._cache[self._make_key(query, thread_id)] = response

    @property
    def stats(self):
        with self._lock:
            return {
                "entries": len(self._cache),
                "hits": self._hits,
                "misses": self._misses,
            }
