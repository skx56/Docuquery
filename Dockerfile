FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home appuser && chown appuser:appuser /app \
    && pip install --no-cache-dir uv

COPY --chown=appuser:appuser pyproject.toml uv.lock* ./
USER appuser
RUN uv sync --frozen --no-dev || uv sync --no-dev

COPY --chown=appuser:appuser app/ app/
COPY --chown=appuser:appuser documents/ documents/
COPY --chown=appuser:appuser static/ static/
RUN mkdir -p /app/data/chroma

ENV IN_CONTAINER=1
ENV CHROMA_DIR=/app/data/chroma
ENV DOCUMENTS_DIR=/app/documents
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD [".venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]