"""Stateless model endpoint. No document content is loaded by the HTTP worker."""

import hashlib
import json
import logging
import time
from collections import Counter
from contextlib import asynccontextmanager
from threading import Lock

from cachetools import TTLCache
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from openai import OpenAIError
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from .config import chat_model, settings
from .models import ChatRequest, ChatResponse
from .security import injection, mask

config = settings()
limiter = Limiter(key_func=get_remote_address)
lock = Lock()
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    app.state.models = [
        chat_model(name) for name in (config.primary_model, config.fallback_model)
    ]
    app.state.cache = TTLCache(512, ttl=config.cache_ttl_seconds)
    app.state.stats = Counter()
    yield
    app.state.cache.clear()


app = FastAPI(title="Docuquery", lifespan=lifespan)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def limited(request, exc):
    return JSONResponse({"detail": "Too many requests"}, status_code=429)


@app.get("/health")
def health():
    return {"status": "healthy", "models_configured": bool(app.state.models)}


@app.get("/metrics")
def metrics():
    with lock:
        stats = app.state.stats.copy()
    count = stats["requests"]
    return {
        "total_requests": count,
        "errors": stats["errors"],
        "avg_latency_ms": round(stats["elapsed"] / max(count, 1), 2),
        "cache_hits": stats["hits"],
        "input_tokens": stats["input_tokens"],
        "output_tokens": stats["output_tokens"],
    }


@app.get("/cache/stats")
def cache_stats():
    with lock:
        return {
            "entries": len(app.state.cache),
            "hits": app.state.stats["hits"],
            "misses": app.state.stats["misses"],
        }


@app.post("/chat")
@limiter.limit(config.rate_limit)
def chat(request: Request, body: ChatRequest) -> ChatResponse:
    start = time.perf_counter()
    success = cached = False
    usage = {}
    try:
        if injection.search(body.message):
            raise HTTPException(400, "Blocked instruction")
        text = mask(body.message)
        key = hashlib.sha256(json.dumps([body.thread_id, text]).encode()).digest()
        with lock:
            reply = app.state.cache.get(key)
            cached = reply is not None
            app.state.stats["hits" if cached else "misses"] += 1
        if not cached:
            for model in app.state.models:
                try:
                    result = model.invoke(text)
                    if not result.text.strip():
                        continue
                    usage = result.usage_metadata or {}
                    reply = mask(result.text), model.model_name
                    break
                except (OpenAIError, TimeoutError) as exc:
                    logger.warning(json.dumps({"provider_error": type(exc).__name__}))
            else:
                raise HTTPException(503, "Models unavailable. Please retry later.")
            with lock:
                app.state.cache[key] = reply
        success = True
        return ChatResponse(
            response=reply[0],
            model_used=reply[1],
            thread_id=body.thread_id,
            cached=cached,
            processing_time_ms=round((time.perf_counter() - start) * 1000, 2),
        )
    finally:
        elapsed = (time.perf_counter() - start) * 1000
        with lock:
            app.state.stats.update(
                requests=1,
                errors=int(not success),
                elapsed=elapsed,
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
            )
        logger.info(
            json.dumps({"success": success, "cached": cached, "ms": round(elapsed, 2)})
        )
