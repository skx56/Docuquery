"""Chat and temporary document workspaces."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from httpx import HTTPError
from ollama import ResponseError
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from .agent import ProductionAgent
from .cache import ResponseCache, redis_client
from .config import chat_model, get_settings
from .models import ChatRequest, ChatResponse, HealthResponse, MetricsResponse
from .monitoring import MetricsCollector, RequestTimer
from .security import SecurityPipeline
from .workspace import Question, ask_documents

config = get_settings()
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app):
    app.state.agent = ProductionAgent(
        chat_model(config.primary_model),
        chat_model(config.fallback_model),
        config.max_retries,
    )
    app.state.cache = ResponseCache(
        redis_client(config.redis_url),
        config.cache_ttl_seconds,
        (config.primary_model, config.fallback_model),
    )
    app.state.metrics = MetricsCollector()
    app.state.security = SecurityPipeline()
    try:
        yield
    finally:
        app.state.cache.close()


app = FastAPI(title="Docuquery", lifespan=lifespan)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def limited(request, exc):
    return JSONResponse({"detail": "Too many requests"}, status_code=429)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="healthy", models_configured=app.state.agent is not None
    )


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    return app.state.metrics.summary


@app.get("/cache/stats")
def cache_stats():
    return app.state.cache.stats


@app.post("/chat", response_model=ChatResponse)
@limiter.limit(config.rate_limit)
def chat(request: Request, body: ChatRequest):
    timer = RequestTimer()
    state = request.app.state
    success = cached = False
    usage = {}
    try:
        allowed, message = state.security.check_input(body.message)
        if not allowed:
            raise HTTPException(400, "Blocked instruction")
        reply = state.cache.get(message, body.thread_id)
        cached = reply is not None
        if not cached:
            result = state.agent.invoke(message)
            if result.get("error"):
                raise HTTPException(503, result["error"])
            usage = result["usage"]
            reply = (
                state.security.check_output(result["response"]),
                result["model_used"],
            )
            state.cache.set(message, reply, body.thread_id)
        success = True
        return ChatResponse(
            response=reply[0],
            model_used=reply[1],
            cached=cached,
            thread_id=body.thread_id,
            processing_time_ms=timer.elapsed_ms,
        )
    finally:
        state.metrics.record_request(
            timer.elapsed_ms, usage, cache_hit=cached, error=not success
        )


WEB = Path(__file__).resolve().parents[1] / "docs"


@app.post("/api/ask")
@limiter.limit("8/minute")
def ask(request: Request, body: Question):
    if not request.app.state.security.sanitizer.check(body.question):
        raise HTTPException(400, "Blocked instruction")
    try:
        return ask_documents(body)
    except (ConnectionError, HTTPError, ResponseError, TimeoutError) as exc:
        raise HTTPException(503, "Start Ollama and check your local models.") from exc


@app.get("/", include_in_schema=False)
def workspace():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace('data-local="false"', 'data-local="true"'))


app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")
