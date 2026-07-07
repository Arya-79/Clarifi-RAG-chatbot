"""
FastAPI application entry point.

Creates the app, wires up middleware, exception handlers, and routers.
Run with: uvicorn app.main:app --reload
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.utils.exceptions import RAGException
from app.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle hooks."""
    # --- Startup ---
    setup_logging()
    settings = get_settings()

    # Ensure data directories exist
    Path(settings.vector_db_path).mkdir(parents=True, exist_ok=True)
    settings.pdf_storage_path.mkdir(parents=True, exist_ok=True)

    # Create the relational schema if it isn't there yet. In production
    # Alembic migrations own the schema; this is a safety net for fresh
    # environments and local development.
    from app.db.session import dispose_engine, init_db

    init_db()

    logger.info(
        "application_startup",
        llm_provider=settings.llm_provider.value,
        embedding_provider=settings.embedding_provider.value,
        model=settings.model_name,
        chunk_size=settings.chunk_size,
        top_k=settings.top_k,
        database="postgresql" if settings.is_postgres else "sqlite",
        storage="s3" if settings.use_s3 else "local",
    )
    yield
    # --- Shutdown ---
    # Return pooled database connections cleanly rather than letting the
    # process exit with sockets still open.
    dispose_engine()
    logger.info("application_shutdown")


app = FastAPI(
    title="ClariFi API",
    description=(
        "ClariFi — a financial-inclusion assistant. Upload a loan agreement or "
        "financial document and get plain-language, source-cited answers about "
        "interest, EMIs, fees and penalties. Built on Retrieval-Augmented Generation."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ---- Middleware (order matters: last added = first executed) ----
# CORS must be outermost
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate limiting (runs before auth so rate-limited clients don't waste auth cycles)
from app.api.middleware import APIKeyMiddleware, RateLimitMiddleware

app.add_middleware(RateLimitMiddleware)
app.add_middleware(APIKeyMiddleware)


# ---- Global Exception Handler ----
@app.exception_handler(RAGException)
async def rag_exception_handler(request: Request, exc: RAGException):
    """Catch all custom RAG exceptions and return structured JSON errors."""
    logger.error(
        "rag_error",
        error_type=type(exc).__name__,
        detail=exc.detail,
        path=str(request.url),
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "error_type": type(exc).__name__,
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    """Catch-all for unexpected errors — never leak stack traces."""
    logger.exception(
        "unhandled_error",
        error_type=type(exc).__name__,
        path=str(request.url),
    )
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An unexpected error occurred.",
            "error_type": "InternalServerError",
        },
    )


# ---- Register Routers ----
from app.api.routes import router as api_router

app.include_router(api_router, prefix="/api/v1")


# ---- Serve Frontend ----
# The React app is built to app/static/dist by `npm run build`. If that
# build exists it is served; otherwise we fall back to the legacy single
# file UI, and finally to the API docs. This means the backend runs
# whether or not the frontend has been built.
_STATIC_DIR = Path(__file__).parent / "static"
_REACT_DIST = _STATIC_DIR / "dist"

if (_REACT_DIST / "assets").is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=_REACT_DIST / "assets"),
        name="assets",
    )


@app.get("/", include_in_schema=False)
async def root():
    """Serve the web UI."""
    react_index = _REACT_DIST / "index.html"
    if react_index.exists():
        return FileResponse(react_index)

    legacy_index = _STATIC_DIR / "index.html"
    if legacy_index.exists():
        return FileResponse(legacy_index)

    return RedirectResponse(url="/docs")
