"""API request and response models."""

from datetime import datetime, timezone

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    thread_id: str = Field(default="default")


class ChatResponse(BaseModel):
    response: str
    thread_id: str
    model_used: str
    cached: bool = False
    processing_time_ms: float
    security_notes: list[str] = Field(default_factory=list)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class HealthResponse(BaseModel):
    status: str = "healthy"
    environment: str
    version: str = "1.0.0"
    llm_provider: str
    checks: dict = Field(default_factory=dict)


class MetricsResponse(BaseModel):
    total_requests: int
    total_errors: int
    error_rate: str
    avg_latency_ms: float
    cache_hit_rate: str
    total_input_tokens: int
    total_output_tokens: int


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    thread_id: str = Field(default="default")
    agentic: bool = False


class SourceHit(BaseModel):
    source: str
    page: int | None = None
    content: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceHit] = Field(default_factory=list)
    thread_id: str
    model_used: str
    cached: bool = False
    processing_time_ms: float
    rewritten_query: str | None = None
    security_notes: list[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    files: int
    chunks: int
    sources: list[dict] = Field(default_factory=list)