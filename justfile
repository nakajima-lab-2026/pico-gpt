default: fix check test

setup:
  uv sync
  uv run nbstripout --install
  uv run pre-commit install

fix:
  uv run ruff check --fix
  uv run ruff format
  -uv run pre-commit run --all-files

check:
  uv run ruff check
  uv run pyright
  uv run pre-commit run --all-files

test:
  uv run pytest
