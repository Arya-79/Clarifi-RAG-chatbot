# ClariFi — Financial Documents, Made Clear

**A financial-inclusion assistant that helps everyday people understand their loan agreements and financial documents.** Upload a loan agreement, insurance policy, or financial statement and ask questions in plain language — ClariFi explains interest rates, EMIs, hidden fees, and penalties, and flags anything risky *before you sign*. Every answer is grounded in your document with source page citations, so it never makes things up.

**The problem it solves:** Millions of people sign loan and financial agreements they don't fully understand, exposing them to predatory terms and hidden charges. ClariFi closes that information gap by turning dense financial paperwork into clear, cited, plain-language answers.

Built as a production-quality Retrieval-Augmented Generation (RAG) application with LangChain, FastAPI, ChromaDB, and a React front end.

## Architecture

```
User Question
     │
     ▼
┌──────────────────────────────────────┐
│           FastAPI Server             │
│  (Rate Limiting → Auth → Routing)   │
└──────────────┬───────────────────────┘
               │
     ┌─────────▼──────────┐
     │     RAG Chain       │
     │                     │
     │  1. Contextualize   │◄── Chat History
     │     (rewrite Q)     │    (in-memory)
     │                     │
     │  2. Retrieve        │◄── Vector Store (ChromaDB)
     │     (top-K chunks)  │    + BM25 (hybrid mode)
     │                     │
     │  3. Rerank          │◄── Cross-Encoder (optional)
     │     (precision)     │
     │                     │
     │  4. Generate        │◄── LLM (OpenAI / Gemini)
     │     (grounded A)    │
     └─────────────────────┘
```

**Ingestion pipeline:**

```
PDF Upload → Validate → Extract Text → Split Chunks → Embed → Store in ChromaDB
     │                                                              │
     └─── (async mode) ──► Background Task ──► Poll for status ────┘
```

**Key design decisions:**

- Explicit pipeline steps (not `create_retrieval_chain`) for full control over error handling and metadata
- Content-hash deduplication prevents re-indexing duplicate uploads
- Three retrieval strategies: similarity, MMR (diversity), and hybrid (BM25 + vector with RRF)
- Optional cross-encoder reranking for precision-critical use cases
- Conversation memory with automatic pruning keeps multi-turn chats within token limits
- Streaming support via Server-Sent Events for real-time responses
- API key authentication and per-IP rate limiting for production security
- Background indexing for large PDFs that take time to process

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | FastAPI + Uvicorn |
| RAG Orchestration | LangChain |
| Vector Database | ChromaDB (persistent) |
| LLM | OpenAI GPT-4o-mini (default) / Google Gemini |
| Embeddings | OpenAI text-embedding-3-small (default) / Google / SentenceTransformers |
| PDF Parsing | PyPDF |
| Text Splitting | RecursiveCharacterTextSplitter |
| Hybrid Search | BM25Okapi + Reciprocal Rank Fusion |
| Reranking | Cross-Encoder (ms-marco-MiniLM-L-6-v2) |
| Auth | API key middleware |
| Rate Limiting | Sliding window (in-memory) |
| Logging | structlog |
| Validation | Pydantic v2 |
| Containerization | Docker + docker-compose |
| Cloud / Deployment | AWS ECS Fargate + ECR + S3 + RDS (PostgreSQL) + Secrets Manager |
| Relational Store | PostgreSQL (RDS) via SQLAlchemy + Alembic migrations |
| Object Storage | Amazon S3 (boto3) for PDF persistence |
| CI/CD | GitHub Actions (test → build → deploy via OIDC) |
| Code Quality | Ruff + mypy + pre-commit |

## Project Structure

```
rag/
├── app/
│   ├── api/
│   │   ├── dependencies.py    # FastAPI dependency injection
│   │   ├── middleware.py       # Auth + rate limiting middleware
│   │   ├── routes.py          # All API endpoints
│   │   └── schemas.py         # Pydantic request/response models
│   ├── rag/
│   │   ├── chain.py           # RAG pipeline orchestration
│   │   ├── embeddings.py      # Embedding model factory
│   │   ├── history.py         # Conversation memory manager
│   │   ├── llm.py             # LLM model factory
│   │   ├── loader.py          # PDF document loader
│   │   ├── prompts.py         # Prompt templates
│   │   ├── reranker.py        # Cross-encoder reranking
│   │   ├── retriever.py       # Retrieval strategies (similarity/MMR/hybrid)
│   │   ├── splitter.py        # Text chunking
│   │   └── vectorstore.py     # ChromaDB wrapper
│   ├── services/
│   │   ├── background.py            # Background task manager
│   │   ├── document_service.py      # Document lifecycle management
│   │   └── vectorstore_service.py   # Vector store facade
│   ├── utils/
│   │   ├── exceptions.py     # Custom exception hierarchy
│   │   ├── file_utils.py     # File validation & sanitization
│   │   └── logger.py         # Structured logging setup
│   ├── config.py              # Pydantic Settings configuration
│   └── main.py                # FastAPI application entry point
├── data/
│   ├── pdfs/                  # Stored PDF files
│   └── chroma_db/             # Persisted vector database
├── tests/
│   ├── conftest.py            # Shared test fixtures
│   ├── test_api.py            # API integration tests
│   ├── test_background.py     # Background task tests
│   ├── test_config.py         # Configuration tests
│   ├── test_file_utils.py     # File utility tests
│   ├── test_history.py        # Chat history tests
│   ├── test_loader.py         # PDF loader tests
│   ├── test_middleware.py     # Auth & rate limit tests
│   ├── test_reranker.py       # Reranker tests
│   └── test_splitter.py       # Text splitter tests
├── .dockerignore
├── .env.example               # Environment variable template
├── .gitignore
├── Dockerfile                 # Multi-stage Docker build
├── Makefile                   # Common dev commands
├── docker-compose.yml         # Container orchestration
├── pre-commit-config.yaml     # Pre-commit hooks (rename to .pre-commit-config.yaml)
├── pyproject.toml             # Tool configuration (pytest, ruff, mypy)
├── requirements.txt
└── README.md
```

## Installation

**Prerequisites:** Python 3.11+

```bash
# Clone the repository
git clone <repo-url>
cd rag

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

**With Make (recommended):**
```bash
make install          # Install production deps
make dev              # Install dev deps + pre-commit hooks
```

**With Docker:**
```bash
cp .env.example .env  # Edit with your API key
docker compose up -d  # Build and run
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | OpenAI API key (required for OpenAI provider) |
| `GOOGLE_API_KEY` | — | Google API key (required for Google provider) |
| `LLM_PROVIDER` | `openai` | LLM provider: `openai` or `google` |
| `MODEL_NAME` | `gpt-4o-mini` | Model name (provider-specific) |
| `EMBEDDING_PROVIDER` | `openai` | Embedding provider: `openai`, `google`, or `sentence-transformers` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model name |
| `LLM_TEMPERATURE` | `0.1` | Generation temperature (0.0–1.0) |
| `CHUNK_SIZE` | `1000` | Maximum chunk size in characters |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `TOP_K` | `5` | Number of chunks to retrieve |
| `RETRIEVAL_STRATEGY` | `similarity` | Strategy: `similarity`, `mmr`, or `hybrid` |
| `MMR_LAMBDA` | `0.5` | MMR diversity factor (0.0–1.0) |
| `ENABLE_RERANKING` | `false` | Enable cross-encoder reranking |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model |
| `RERANK_TOP_K` | `3` | Results to keep after reranking |
| `VECTOR_DB_PATH` | `./data/chroma_db` | ChromaDB persistence directory |
| `API_KEY` | — | Optional API key for endpoint authentication |
| `RATE_LIMIT_RPM` | `60` | Max requests per minute per client IP |
| `MAX_UPLOAD_SIZE_MB` | `50` | Maximum PDF upload size |
| `MAX_HISTORY_TURNS` | `10` | Conversation turns to retain |
| `LOG_LEVEL` | `INFO` | Logging level |

## Running the Application

```bash
# Development (with hot reload)
make run
# or: uvicorn app.main:app --reload

# Production
make run-prod
# or: uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2

# Docker
docker compose up -d
```

The API is available at `http://localhost:8000`, with Swagger docs at `/docs` and ReDoc at `/redoc`.

## API Documentation

### POST /api/v1/upload

Upload and index a PDF document (synchronous).

```bash
curl -X POST http://localhost:8000/api/v1/upload \
  -H "X-API-Key: your-key" \
  -F "file=@document.pdf"
```

**Response (201):**
```json
{
  "message": "Document 'document.pdf' uploaded and indexed successfully.",
  "document": {
    "id": "a1b2c3d4...",
    "filename": "document.pdf",
    "page_count": 142,
    "chunk_count": 287,
    "indexed_at": "2024-01-15T10:30:00Z",
    "file_size_bytes": 2048576
  }
}
```

### POST /api/v1/upload/async

Upload a PDF for background indexing (returns immediately).

```bash
curl -X POST http://localhost:8000/api/v1/upload/async \
  -F "file=@large_document.pdf"
```

**Response (202):**
```json
{
  "message": "Document 'large_document.pdf' queued for background indexing.",
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "status_url": "/api/v1/tasks/550e8400-e29b-41d4-a716-446655440000"
}
```

### GET /api/v1/tasks/{task_id}

Poll background task status.

```bash
curl http://localhost:8000/api/v1/tasks/550e8400-...
```

**Response:**
```json
{
  "task_id": "550e8400-...",
  "filename": "large_document.pdf",
  "status": "completed",
  "progress": "Indexing complete.",
  "document_id": "a1b2c3d4...",
  "created_at": "2024-01-15T10:30:00Z",
  "completed_at": "2024-01-15T10:30:45Z",
  "error": null
}
```

### GET /api/v1/documents

List all indexed documents.

```bash
curl http://localhost:8000/api/v1/documents
```

### POST /api/v1/chat

Ask a question about indexed documents.

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the key findings in chapter 3?"
  }'
```

**Response (200):**
```json
{
  "answer": "According to page 45, the key findings in chapter 3 include...",
  "sources": [
    {
      "page": 45,
      "content": "The study found that...",
      "score": 0.9234
    },
    {
      "page": 47,
      "content": "Furthermore, the analysis revealed...",
      "score": 0.8891
    }
  ],
  "session_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

**Multi-turn conversation:**
```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Can you elaborate on the second point?",
    "session_id": "550e8400-e29b-41d4-a716-446655440000"
  }'
```

**Advanced query with filters:**
```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What does chapter 5 discuss?",
    "document_id": "a1b2c3d4...",
    "top_k": 10,
    "strategy": "hybrid",
    "filters": {
      "page_start": 50,
      "page_end": 80
    }
  }'
```

### POST /api/v1/chat/stream

Stream a response via Server-Sent Events.

```bash
curl -N http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the conclusion?"}'
```

**Event stream:**
```
data: {"type": "sources", "session_id": "...", "sources": [...]}

data: {"type": "token", "content": "The"}

data: {"type": "token", "content": " conclusion"}

data: {"type": "done", "session_id": "..."}
```

### DELETE /api/v1/documents/{id}

Delete a document and its vectors.

```bash
curl -X DELETE http://localhost:8000/api/v1/documents/a1b2c3d4...
```

### GET /api/v1/health

Health check (bypasses auth and rate limiting).

```bash
curl http://localhost:8000/api/v1/health
```

## Authentication

If `API_KEY` is set in your `.env`, all endpoints (except `/health`, `/docs`, `/redoc`) require the `X-API-Key` header:

```bash
curl -H "X-API-Key: your-secret-key" http://localhost:8000/api/v1/documents
```

If `API_KEY` is not set, all endpoints are open (suitable for development).

## Rate Limiting

Requests are limited to `RATE_LIMIT_RPM` per minute per client IP (default: 60). Rate limit headers are included in every response:

```
X-RateLimit-Limit: 60
X-RateLimit-Remaining: 57
```

Exceeding the limit returns `429 Too Many Requests` with a `Retry-After` header.

## Running Tests

```bash
make test             # Run all tests
make test-cov         # Run with coverage report
make check            # Lint + typecheck + test
```

Or directly:
```bash
pytest tests/ -v
```

## Development

```bash
make dev              # Install dev dependencies + pre-commit
make lint             # Lint with ruff
make format           # Auto-format with ruff
make typecheck        # Type check with mypy
make clean            # Remove caches and build artifacts
make clean-data       # Remove all indexed PDFs and vectors
```

## Docker

```bash
make docker-build     # Build the image
make docker-up        # Start containers
make docker-down      # Stop containers
make docker-logs      # Tail logs
```

The Docker image uses a multi-stage build (builder + slim runtime), runs as non-root, and includes a health check. Data is persisted via named volumes.

## Deployment on AWS

The same container runs in production on **AWS**, built to scale horizontally behind a load balancer. Full runbook in [`deploy/README.md`](deploy/README.md).

```
                    ┌─────────────┐
   GitHub Actions ─►│     ECR     │  (container registry)
   (OIDC, no keys)  └──────┬──────┘
                           │ pull image
                    ┌──────▼───────────────┐
   Client ──► ALB ─►│  ECS Fargate task(s) │  FastAPI + React bundle
                    └───┬───────────┬──────┘
                        │           │
              ┌─────────▼──┐   ┌────▼─────────┐
              │ RDS        │   │ S3 bucket    │
              │ PostgreSQL │   │ (PDF storage)│
              └────────────┘   └──────────────┘
              Secrets Manager ► DB URL + API keys injected at task start
```

| AWS Service | Role in the app | Where it's wired |
|-------------|-----------------|------------------|
| **ECS Fargate** | Runs the container; scale by raising task count | `deploy/ecs-task-definition.json` |
| **ECR** | Stores the built image | `deploy/deploy.sh` |
| **S3** | Durable PDF storage (local disk in dev) | `app/services/storage_service.py` (`S3Storage`) |
| **RDS (PostgreSQL)** | Chat sessions, messages, document metadata | `app/db/session.py` (pooling + `pool_pre_ping` for RDS) |
| **Secrets Manager** | Injects `DATABASE_URL`, API keys — no secrets in the image | `deploy/ecs-task-definition.json` |
| **IAM (two roles)** | Least-privilege execution vs. task role | `deploy/iam-task-policy.json` |

**Design choices that make it AWS-ready:**

- **Stateless tasks** — sessions and documents live in RDS/S3, not local memory, so any task can serve any request and you scale by adding tasks.
- **No static credentials** — boto3 uses the task role via the instance metadata endpoint; CI authenticates with AWS over **OIDC** instead of stored access keys.
- **Backend switches by config** — set `S3_BUCKET` and a Postgres `DATABASE_URL` and the app uses S3 + RDS; unset them and it runs fully locally with disk + SQLite (zero infra).
- **Migrations on deploy** — `docker/entrypoint.sh` runs `alembic upgrade head` before the server starts.

```bash
./deploy/deploy.sh          # build → push to ECR → roll out new ECS deployment
```

## Features

- **Multiple PDF support** — Upload and query across multiple documents
- **Conversation memory** — Multi-turn follow-up questions with context
- **Streaming responses** — Real-time SSE streaming for chat
- **Hybrid search** — BM25 keyword matching + vector similarity with Reciprocal Rank Fusion
- **MMR retrieval** — Maximal Marginal Relevance for diverse results
- **Cross-encoder reranking** — Optional precision boost via ms-marco-MiniLM-L-6-v2
- **Metadata filtering** — Filter by page range or source filename
- **Per-request overrides** — Override top_k and strategy per chat request
- **Background indexing** — Async PDF processing with status polling
- **Deduplication** — Content-hash detection skips re-indexing identical PDFs
- **Source citations** — Every answer includes page numbers and source text
- **Document management** — Upload, list, inspect, and delete documents
- **API key authentication** — Optional header-based auth
- **Rate limiting** — Per-IP sliding window with rate limit headers
- **Configurable** — All RAG parameters tunable via environment variables
- **Structured logging** — Machine-parseable logs with timing data
- **Error handling** — Typed exceptions with proper HTTP status codes
- **Swagger docs** — Auto-generated interactive API documentation
- **Docker support** — Multi-stage build with docker-compose
- **AWS-native deployment** — ECS Fargate + ECR + S3 + RDS + Secrets Manager, deployed via GitHub Actions over OIDC
- **Code quality** — Ruff linting, mypy type checking, pre-commit hooks
- **Comprehensive tests** — 100+ tests covering all components

## Future Improvements

- Redis-backed chat history for horizontal scaling
- Redis-backed rate limiting for multi-instance deployments
- Batch upload endpoint for multiple PDFs
- WebSocket support as an alternative to SSE
- PDF table and image extraction (OCR)
- Evaluation framework (RAGAS) for retrieval quality metrics
- Kubernetes deployment manifests
- OpenTelemetry tracing integration
