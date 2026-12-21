"""Manual cache walkthrough used while building the response cache."""

import time

from app.cache import ResponseCache

cache = ResponseCache(ttl_seconds=3)

cache.set("What is Python?", "Python is a programming language.")
print("1. Store:", cache.get("What is Python?"))
print("2. Case-insensitive hit:", cache.get("what is python?"))
print("3. Miss:", cache.get("What is JavaScript?"))
print("4. Stats after lookups:", cache.stats)
print("5. Waiting 4 seconds for TTL expiration...")
time.sleep(4)
print("6. After TTL:", cache.get("What is Python?"))
print("7. Final stats:", cache.stats)
