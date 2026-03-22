.PHONY: install install-dev install-all lint format type-check test test-gpu clean demo help

PYTHON := python3
PIP := pip

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install core dependencies only
	$(PIP) install -e .

install-dev:  ## Install core + dev dependencies
	$(PIP) install -e ".[dev]"

install-all:  ## Install everything including optional ML deps (run install sequence manually for CUDA compat)
	$(PIP) install -e ".[all,dev]"

install-sequence:  ## Correct CUDA-aware install sequence (avoids dependency hell)
	@echo "==> Step 1: Install PyTorch with CUDA 12.4"
	$(PIP) install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
	@echo "==> Step 2: Install bitsandbytes"
	$(PIP) install bitsandbytes>=0.43
	@echo "==> Step 3: Install auto-gptq"
	$(PIP) install auto-gptq --no-build-isolation
	@echo "==> Step 4: Install autoawq"
	$(PIP) install autoawq
	@echo "==> Step 5: Install optimum + onnxruntime-gpu"
	$(PIP) install "optimum[onnxruntime-gpu]"
	@echo "==> Step 6: Install lm-eval for accuracy benchmarks"
	$(PIP) install lm-eval>=0.4
	@echo "==> Step 7: Install remaining deps"
	$(PIP) install -e ".[dev]"
	@echo "==> Verifying dependencies..."
	$(PYTHON) verify_deps.py

verify:  ## Verify all dependencies are installed correctly
	$(PYTHON) verify_deps.py

lint:  ## Run ruff linter
	ruff check src/ tests/

format:  ## Format code with black + ruff
	black src/ tests/
	ruff check --fix src/ tests/

format-check:  ## Check formatting without making changes
	black --check src/ tests/
	ruff check src/ tests/

type-check:  ## Run mypy type checker
	mypy src/inferx/

test:  ## Run unit tests (GPU mocked — safe for CI)
	pytest tests/ -m "not gpu and not slow and not integration" --cov=inferx --cov-report=term-missing

test-all:  ## Run all tests including slow/integration (requires real GPU)
	pytest tests/ --cov=inferx --cov-report=term-missing --cov-report=html

test-gpu:  ## Run only GPU tests (requires real GPU)
	pytest tests/ -m gpu -v

test-fast:  ## Run tests without coverage (faster)
	pytest tests/ -m "not gpu and not slow and not integration" -v --no-cov

coverage:  ## Generate HTML coverage report
	pytest tests/ -m "not gpu" --cov=inferx --cov-report=html
	@echo "Coverage report at htmlcov/index.html"

clean:  ## Remove build artifacts, caches, and temp files
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -delete
	find . -type d -name ".pytest_cache" -delete
	find . -type d -name ".mypy_cache" -delete
	find . -type d -name ".ruff_cache" -delete
	find . -type d -name "htmlcov" -delete
	rm -f .coverage
	rm -rf dist/ build/

pre-commit-install:  ## Install pre-commit hooks
	pre-commit install

pre-commit:  ## Run pre-commit on all files
	pre-commit run --all-files

demo:  ## Run the demo script (requires GPU + all deps)
	@echo "Running InferX demo..."
	bash scripts/demo.sh

setup-kind:  ## Set up local Kind cluster with GPU support
	bash scripts/setup_kind.sh

download-models:  ## Pre-download all demo models overnight
	@echo "Downloading models (run this overnight)..."
	$(PYTHON) scripts/download_models.py

.DEFAULT_GOAL := help
