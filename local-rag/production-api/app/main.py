"""
Production-Ready FastAPI + LangGraph Application

Rate limiting, security, cache, LangGraph agent, metrics, health checks.
"""

import json
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langsmith import traceable
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.agent import ProductionAgent
from app.cache import ResponseCache
from app.config import get_settings
from app.models import (
    AskRequest,
    AskResponse,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestResponse,
    MetricsResponse,
)
from app.monitoring import MetricsCollector, RequestTimer, get_logger
from app.rag import RagEngine
from app.security import SecurityPipeline

load_dotenv()

security: SecurityPipeline | None = None
cache: ResponseCache | None = None
metrics: MetricsCollector | None = None
agent: ProductionAgent | None = None
rag: RagEngine | None = None
logger = get_logger()
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global security, cache, metrics, agent, rag
    settings = get_settings()
    logger.info(
        "Starting production API...",
        extra={
            "extra_data": {
                "environment": settings.app_env,
                "llm_provider": settings.llm_provider,
                "primary_model": settings.primary_model,
                "tracing_enabled": settings.langchain_tracing_v2,
            }
        },
    )
    security = SecurityPipeline()
    cache = ResponseCache(ttl_seconds=settings.cache_ttl_seconds)
    metrics = MetricsCollector()
    agent = ProductionAgent()
    rag = RagEngine()
    if rag.chunk_count == 0:
        rag.ingest_directory(settings.documents_dir)
    logger.info(
        "RAG index ready",
        extra={"extra_data": {"chunks": rag.chunk_count}},
    )
    logger.info("All components initialized. Ready to serve requests.")
    yield
    logger.info("Shutting down...", extra={"extra_data": metrics.summary})


app = FastAPI(
    title="Production LangGraph API",
    description="Course capstone: security, caching, observability, LangGraph.",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = limiter

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
ALLOWED_UPLOADS = {".pdf", ".md", ".txt"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    logger.warning(
        "Rate limit exceeded",
        extra={"extra_data": {"client_ip": get_remote_address(request)}},
    )
    return JSONResponse(
        status_code=429,
        content={
            "error": "Rate limit exceeded",
            "detail": "Too many requests. Please slow down.",
        },
    )


@app.post("/chat", response_model=ChatResponse)
@limiter.limit(get_settings().rate_limit)
@traceable(name="chat_endpoint")
async def chat(request: Request, body: ChatRequest):
    assert security and cache and metrics and agent
    security_notes: list[str] = []

    with RequestTimer() as timer:
        is_allowed, cleaned_message, notes = security.check_input(body.message)
        security_notes.extend(notes)
        if not is_allowed:
            metrics.record_request(latency_ms=0, error=True)
            raise HTTPException(
                status_code=400,
                detail="Your message was blocked by our security filters.",
            )

        cached_response = cache.get(cleaned_message)
        if cached_response is not None:
            metrics.record_request(latency_ms=0, cache_hit=True)
            return ChatResponse(
                response=cached_response,
                thread_id=body.thread_id,
                model_used="cache",
                cached=True,
                processing_time_ms=0,
                security_notes=security_notes,
            )

        result = agent.invoke(cleaned_message)
        if result.get("error") and result.get("model_used") == "error_handler":
            metrics.record_request(latency_ms=timer.elapsed_ms, error=True)
            raise HTTPException(
                status_code=503,
                detail="Models are temporarily unavailable. Please retry.",
            )

        validated_response, output_warnings = security.check_output(result["response"])
        security_notes.extend(output_warnings)
        cache.set(cleaned_message, validated_response)

    input_tokens = int(len(cleaned_message.split()) * 1.3)
    output_tokens = int(len(validated_response.split()) * 1.3)
    metrics.record_request(
        latency_ms=timer.elapsed_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_hit=False,
    )

    return ChatResponse(
        response=validated_response,
        thread_id=body.thread_id,
        model_used=result["model_used"],
        cached=False,
        processing_time_ms=round(timer.elapsed_ms, 2),
        security_notes=security_notes,
    )


@app.post("/ask", response_model=AskResponse)
@limiter.limit(get_settings().rate_limit)
@traceable(name="ask_endpoint")
async def ask(request: Request, body: AskRequest):
    assert security and cache and metrics and rag
    security_notes: list[str] = []

    with RequestTimer() as timer:
        is_allowed, cleaned_question, notes = security.check_input(body.question)
        security_notes.extend(notes)
        if not is_allowed:
            metrics.record_request(latency_ms=0, error=True)
            raise HTTPException(
                status_code=400,
                detail="Your message was blocked by our security filters.",
            )

        cache_key = f"ask::{cleaned_question}::agentic={body.agentic}"
        cached_response = cache.get(cache_key)
        if cached_response is not None:
            metrics.record_request(latency_ms=0, cache_hit=True)
            matches = rag.retrieve(cleaned_question)
            return AskResponse(
                answer=cached_response,
                sources=matches_to_sources(matches),
                thread_id=body.thread_id,
                model_used="cache",
                cached=True,
                processing_time_ms=0,
                security_notes=security_notes,
            )

        result = rag.ask(cleaned_question, agentic=body.agentic)
        validated_response, output_warnings = security.check_output(result["answer"])
        security_notes.extend(output_warnings)
        cache.set(cache_key, validated_response)

    metrics.record_request(
        latency_ms=timer.elapsed_ms,
        input_tokens=int(len(cleaned_question.split()) * 1.3),
        output_tokens=int(len(validated_response.split()) * 1.3),
        cache_hit=False,
    )
    return AskResponse(
        answer=validated_response,
        sources=result["sources"],
        thread_id=body.thread_id,
        model_used=result["model_used"],
        cached=False,
        processing_time_ms=round(timer.elapsed_ms, 2),
        rewritten_query=result.get("rewritten_query"),
        security_notes=security_notes,
    )


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.post("/ask/stream")
@limiter.limit(get_settings().rate_limit)
async def ask_stream(request: Request, body: AskRequest):
    assert security and cache and metrics and rag

    def generate():
        is_allowed, cleaned_question, notes = security.check_input(body.question)
        yield _sse({"stage": "check", "message": "Checking the question", "progress": 12})
        if not is_allowed:
            metrics.record_request(latency_ms=0, error=True)
            yield _sse(
                {
                    "stage": "error",
                    "message": "Your message was blocked by our security filters.",
                    "progress": 100,
                }
            )
            return

        cache_key = f"ask::{cleaned_question}::agentic={body.agentic}"
        cached_response = cache.get(cache_key)
        if cached_response is not None:
            metrics.record_request(latency_ms=0, cache_hit=True)
            matches = rag.retrieve(cleaned_question)
            yield _sse({"stage": "cache", "message": "Using a cached answer", "progress": 100})
            yield _sse(
                {
                    "stage": "done",
                    "progress": 100,
                    "result": {
                        "answer": cached_response,
                        "sources": matches_to_sources(matches),
                        "model_used": "cache",
                        "cached": True,
                    },
                }
            )
            return

        updates: queue.Queue = queue.Queue()

        def on_progress(stage: str, message: str, progress: int) -> None:
            updates.put({"stage": stage, "message": message, "progress": progress})

        def worker() -> None:
            try:
                with RequestTimer() as timer:
                    result = rag.ask(
                        cleaned_question, agentic=body.agentic, on_progress=on_progress
                    )
                    validated_response, output_warnings = security.check_output(result["answer"])
                    notes.extend(output_warnings)
                    cache.set(cache_key, validated_response)
                metrics.record_request(
                    latency_ms=timer.elapsed_ms,
                    input_tokens=int(len(cleaned_question.split()) * 1.3),
                    output_tokens=int(len(validated_response.split()) * 1.3),
                    cache_hit=False,
                )
                updates.put({"stage": "done", "message": "Answer ready", "progress": 100})
                updates.put(
                    {
                        "stage": "result",
                        "progress": 100,
                        "result": {
                            "answer": validated_response,
                            "sources": result["sources"],
                            "model_used": result["model_used"],
                            "cached": False,
                            "security_notes": notes,
                        },
                    }
                )
            except Exception:
                metrics.record_request(latency_ms=0, error=True)
                updates.put(
                    {
                        "stage": "error",
                        "message": "The search could not be completed.",
                        "progress": 100,
                    }
                )
            finally:
                updates.put(None)

        threading.Thread(target=worker, daemon=True).start()
        while True:
            event = updates.get()
            if event is None:
                break
            yield _sse(event)

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/ingest", response_model=IngestResponse)
async def ingest():
    assert rag
    result = rag.ingest_directory(get_settings().documents_dir)
    return IngestResponse(
        files=result["files"],
        chunks=rag.chunk_count,
        sources=rag.list_sources(),
    )


@app.get("/documents")
async def documents():
    assert rag
    return {"chunks": rag.chunk_count, "sources": rag.list_sources()}


@app.post("/documents/upload", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)):
    assert rag
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_UPLOADS:
        raise HTTPException(status_code=400, detail="Upload a PDF, Markdown, or text file.")

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Files must be 10 MB or smaller.")

    destination = Path(get_settings().documents_dir)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / filename
    target.write_bytes(payload)
    rag.ingest_file(target)
    return IngestResponse(
        files=1,
        chunks=rag.chunk_count,
        sources=rag.list_sources(),
    )


def matches_to_sources(matches) -> list[dict]:
    return [
        {
            "source": str(doc.metadata.get("source", "unknown")),
            "page": doc.metadata.get("page"),
            "content": doc.page_content,
        }
        for doc in matches
    ]


@app.get("/health", response_model=HealthResponse)
async def health():
    settings = get_settings()
    checks = {
        "agent": agent is not None,
        "security": security is not None,
        "cache": cache is not None,
        "rag": rag is not None,
    }
    return HealthResponse(
        status="healthy" if all(checks.values()) else "degraded",
        environment=settings.app_env,
        llm_provider=settings.llm_provider,
        checks=checks,
    )


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    assert metrics
    return MetricsResponse(**metrics.summary)


@app.get("/cache/stats")
async def cache_stats():
    assert cache
    return cache.stats


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")