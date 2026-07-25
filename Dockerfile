# ============================================================================
# Multi-stage Dockerfile for the RAG Chatbot
# ============================================================================
# Stage 1: web      — compile the React frontend with Vite
# Stage 2: builder  — install Python dependencies into a venv
# Stage 3: runtime  — slim image carrying only the venv, the app, and the
#                     compiled frontend assets
#
# Node and the build toolchain never reach the final image, which keeps it
# small and removes compilers from the runtime attack surface.
# ============================================================================

# --------------- Frontend build ---------------
FROM node:20-alpine AS web

WORKDIR /web

# Copy the manifest first so `npm ci` is cached until dependencies change.
COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ ./
# vite.config.js writes to ../app/static/dist, so create the sibling path.
RUN npm run build

# --------------- Python build ---------------
FROM python:3.11-slim AS builder

WORKDIR /build

# System deps for building C extensions (chromadb, sentence-transformers)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# --------------- Runtime ---------------
FROM python:3.11-slim AS runtime

# libpq is needed by psycopg at runtime; the compiler that built it is not.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 curl \
    && rm -rf /var/lib/apt/lists/*

# Security: run as non-root
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY app/ ./app/
COPY alembic/ ./alembic/
COPY alembic.ini ./
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh

# Compiled React bundle from the web stage.
COPY --from=web /app/static/dist ./app/static/dist

RUN chmod +x /usr/local/bin/entrypoint.sh && \
    mkdir -p /app/data/pdfs /app/data/chroma_db && \
    chown -R appuser:appuser /app/data

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/v1/health || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
