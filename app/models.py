from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=10000)
    thread_id: str = Field(default="default", min_length=1, max_length=128)


class ChatResponse(BaseModel):
    response: str
    thread_id: str
    cached: bool
    model_used: str
    processing_time_ms: float
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class HealthResponse(BaseModel):
    status: str
    models_configured: bool


class MetricsResponse(BaseModel):
    total_requests: int
    errors: int
    avg_latency_ms: float
    cache_hits: int
    input_tokens: int
    output_tokens: int
