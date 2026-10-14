#!/bin/sh
# 失敗したらClaudeに直させる。直した後もまだ失敗するなら、無限ループを避けて止めずに人間へ報告する
input=$(cat)
if output=$(cd "$CLAUDE_PROJECT_DIR" && just 2>&1); then
  exit 0
fi
echo "$output" >&2
if printf '%s' "$input" | jq -e '.stop_hook_active' >/dev/null; then
  exit 1
fi
exit 2
