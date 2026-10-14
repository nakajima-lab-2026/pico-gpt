#!/bin/sh
# ruffは明示的に渡されたファイルを拡張子に関わらずPythonとして整形してしまう（JSONも辞書リテラルとして壊れる）ので対象を絞る
path=$(jq -r '.tool_input.file_path // .tool_input.notebook_path')
case "$path" in
  *.py | *.pyi | *.ipynb)
    cd "$CLAUDE_PROJECT_DIR" && uv run ruff format --force-exclude "$path" > /dev/null 2>&1 || true
    ;;
esac
