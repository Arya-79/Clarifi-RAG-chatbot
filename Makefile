.PHONY: help install dev run test lint format clean docker-build docker-up docker-down \
        web-install web-dev web-build migrate migration smoke

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

install: ## Install production dependencies
	pip install -r requirements.txt

dev: ## Install production + dev dependencies
	pip install -r requirements.txt
	pip install ruff mypy pre-commit coverage
	pre-commit install

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

run: ## Start the API server with hot reload
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

run-prod: ## Start the API server in production mode
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2

# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------

web-install: ## Install frontend dependencies
	cd frontend && npm install

web-dev: ## Start the Vite dev server (proxies /api to localhost:8000)
	cd frontend && npm run dev

web-build: ## Compile React into app/static/dist so FastAPI serves it
	cd frontend && npm run build

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

migrate: ## Apply all pending migrations
	alembic upgrade head

migration: ## Autogenerate a migration: make migration m="add x"
	alembic revision --autogenerate -m "$(m)"

downgrade: ## Roll back the most recent migration
	alembic downgrade -1

# ---------------------------------------------------------------------------
# Quality
# ---------------------------------------------------------------------------

test: ## Run all tests
	pytest tests/ -v

smoke: ## End-to-end check against a running server: make smoke pdf=<file.pdf>
	@test -n "$(pdf)" || { echo "Pass a PDF: make smoke pdf=/path/to/file.pdf"; exit 1; }
	@p=$$(eval echo "$(pdf)"); \
	test -f "$$p" || { echo "No such file: $$p"; exit 1; }; \
	./scripts/smoke.sh "$$p"

test-cov: ## Run tests with coverage report
	coverage run -m pytest tests/ -v
	coverage report
	coverage html

lint: ## Lint code with ruff
	ruff check app/ tests/

format: ## Format code with ruff
	ruff format app/ tests/
	ruff check --fix app/ tests/

typecheck: ## Run mypy type checking
	mypy app/

check: lint typecheck test ## Run all checks (lint + typecheck + test)

# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------

docker-build: ## Build Docker image
	docker build -t rag-chatbot .

docker-up: ## Start with docker-compose
	docker compose up -d

docker-down: ## Stop docker-compose
	docker compose down

docker-logs: ## Tail docker-compose logs
	docker compose logs -f

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

clean: ## Remove build artifacts and caches
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	rm -f .coverage

clean-data: ## Remove all indexed data (PDFs + vector DB)
	rm -rf data/chroma_db/*
	rm -rf data/pdfs/*.pdf
	@echo "Data cleared. Keep .gitkeep files."
