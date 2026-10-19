default: fix check test

setup:
  uv sync
  uv run nbstripout --install
  git config core.hooksPath .githooks

fix:
  uv run ruff check --fix
  uv run ruff format

check:
  uv run ruff check
  uv run ruff format --check
  uv run pyright

test:
  uv run pytest
