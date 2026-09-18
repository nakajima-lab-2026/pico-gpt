default: fix check test

setup:
  uv sync
  uv run nbstripout --install
  uv run pre-commit install

fix:
  uv run ruff check --fix
  uv run ruff format

check:
  uv run ruff check
  uv run pyright

test:
  uv run pytest
