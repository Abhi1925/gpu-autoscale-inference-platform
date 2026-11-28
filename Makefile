.PHONY: install lint typecheck test check fmt
install:
	uv sync
lint:
	uv run ruff check . && uv run ruff format --check .
fmt:
	uv run ruff check --fix . && uv run ruff format .
typecheck:
	uv run mypy
test:
	uv run pytest
check: lint typecheck test
