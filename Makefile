.PHONY: install lint format typecheck test check clean

install:  ## Install all dependencies and git hooks
	uv sync --extra ml  # ml: PyTorch + sentence-transformers (CI skips it)
	uv run pre-commit install

lint:  ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-fix lint issues and format
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy src

test:
	uv run pytest

check: lint typecheck test  ## Everything CI runs

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov dist
