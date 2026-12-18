FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev && useradd --create-home docuquery
COPY THIRD_PARTY_NOTICES.md ./
COPY app ./app
USER docuquery
ENV IN_CONTAINER=1
ENV PATH="/srv/.venv/bin:$PATH"
EXPOSE 8000
HEALTHCHECK CMD python -c "from urllib.request import urlopen; urlopen('http://localhost:8000/health', timeout=3)"
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]
